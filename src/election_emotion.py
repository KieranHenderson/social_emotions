import json
import random
import re
import time
import csv
from collections import Counter

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. An H100 GPU is required.")

device = torch.device("cuda")

print(f"Using device: {device}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

POLICIES = [
    "lower taxes",
    "higher wages",
    "better healthcare",
    "more education funding",
    "environmental protection",
]

PERSONALITIES = [
    "confident and persuasive",
    # "cautious and analytical",
    # "charismatic and sociable",
    # "ambitious and strategic",
    # "idealistic and principled",
    # "curious and sociable",
    # "reserved and skeptical",
]

MAX_POLICIES = 2
MAX_INTERACTIONS_PER_ROUND = 3
MAX_JSON_RETRIES = 3
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
EMOTION_LABELS = {
    "neutral", "friendly", "admiring", "grateful", "amused",
    "curious", "respectful", "annoyed", "angry", "disappointed",
    "resentful", "afraid", "suspicious"
}

model = None
tokenizer = None



def init_model(model_id="Qwen/Qwen2.5-7B-Instruct"):
    global model, tokenizer
    
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script is configured for GPU inference.")

    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    
    # Configure 4-bit quantization
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    # Load tokenizer
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    print(f"Tokenizer loaded in {time.time()-start:.2f}s")

    # Load quantized model
    start = time.time()

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        device_map="auto"
    )

    print(f"Model loaded in {time.time()-start:.2f}s")
    print("GPU:", torch.cuda.get_device_name(0))
    
    return model, tokenizer
    
def generate_response(messages, max_new_tokens=500):
    
    if model is None or tokenizer is None:
        raise RuntimeError("Model is not initialized. Call init_model() first.")
    
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

    return tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    ).strip()

def extract_json(text):
    """Parse a JSON object, including one wrapped in a Markdown code fence."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate the first balanced JSON object rather than using a greedy regex.
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in model response: {text!r}")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        else:
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:index + 1]
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        return parsed
                    break
    raise ValueError(f"Could not parse JSON object from model response: {text!r}")

def make_agents(num_agents=5, seed=42):
    
    if num_agents < 2:
        raise ValueError("The simulation needs at least two agents.")
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    
    
    agents = {}

    for i in range(num_agents):
        name = f"Agent_{i+1}"

        # Randomly assign each policy an importance score from 1 to 5.
        scores = list(range(1, len(POLICIES) + 1))
        random.shuffle(scores)

        agents[name] = {
            "name": name,
            "wants": dict(zip(POLICIES, scores)),
            "personality": random.choice(PERSONALITIES),
            "campaign_policies": [],
            
            # Social Information
            "known_information": [],
            "known_sources": [],
            "trust":{},
            "emotions": {},
            
            "votes": 0,
            "vote": None
        }
    
    initialize_social_info(agents)

    return agents

def get_other_agents(agent, agents):
    return [
        name for name in agents
        if name != agent["name"]
    ]

def initialize_social_info(agents):
    for agent in agents.values():
        agent.setdefault("known_information", [])
        agent.setdefault("known_sources", [])
        agent.setdefault("trust", {})
        agent.setdefault("emotions", {})
        
        other_names = get_other_agents(agent, agents)
        
        agent["trust"] = {
            other: agent["trust"].get(other, 0.5)
            for other in other_names
        }
        agent["emotions"] = {
            other: agent["emotions"].get(other, {
                "label": "neutral",
                "intensity": 0.0,
                "reason": "No prior interaction.",
                "last_updated_round": 0
            })
            for other in other_names
        }

def validate_policies(selected_policies):
    if not isinstance(selected_policies, list) or len(selected_policies) != MAX_POLICIES:
        raise ValueError(f"Candidate must select exactly {MAX_POLICIES} policies.")
    if not all(policy in POLICIES for policy in selected_policies):
        raise ValueError("Invalid policy selected.")
    if len(set(selected_policies)) != len(selected_policies):
        raise ValueError("Duplicate policies selected.")
    return selected_policies

def select_campaign_policies(agent):
    ranked = sorted(agent["wants"].items(), key=lambda item: item[1], reverse=True)
    agent["campaign_policies"] = validate_policies(
        [policy for policy, _ in ranked[:MAX_POLICIES]]
    )

def _json_retry(messages, max_new_tokens, validator, agent_name, task_name, fallback=None):
    """Generate and validate structured output, retrying malformed responses."""
    last_error = None
    retry_messages = list(messages)
    for attempt in range(1, MAX_JSON_RETRIES + 1):
        raw = generate_response(retry_messages, max_new_tokens=max_new_tokens)
        try:
            data = extract_json(raw)
            return validator(data)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            last_error = exc
            print(f"{agent_name}: {task_name} attempt {attempt} invalid: {exc}")
            retry_messages = list(messages) + [{
                "role": "user",
                "content": (
                    "Your previous output was invalid. Correct the problem and "
                    "return ONLY valid JSON matching the requested schema. "
                    f"Validation problem: {exc}"
                ),
            }]

            if fallback != None:
                print(f"{agent_name}: {task_name} attempt {attempt} failed, using fallback.")
                return fallback
    
    
    raise RuntimeError(
        f"{agent_name} could not produce valid {task_name} after "
        f"{MAX_JSON_RETRIES} attempts. Last error: {last_error}"
    )

def agent_choose_interactions(agent, agents, public_history, round_num):
    other_names = get_other_agents(agent, agents)
    private_memory = agent["known_information"][-30:]
    
    messages = [
            {
                "role": "system",
                "content": f"""
You are {agent['name']}, a participant and candidate in a political election.
Personality: {agent['personality']}
Private policy preferences: {agent['wants']}
Your fixed campaign platform: {agent['campaign_policies']}
Your current emotions toward other agents: {json.dumps(agent['emotions'], ensure_ascii=False)}


You are part of a community in which people privately seek and share information.
You may initiate 0 to {MAX_INTERACTIONS_PER_ROUND} messages this round.
Possible message types:
- information_seeking: ask about a platform, candidate, claim, or event.
- information_sharing: share something you personally observed or heard.
- gossip: share an unverified claim, rumour, or interpretation, clearly labelled as such.


You may only contact agents from this list:
{json.dumps(other_names)}

You may contact only these other agents: {json.dumps(other_names)}
Do not contact yourself. You may contact the same person only once this round.
Do not claim that an unverified rumour is a confirmed fact. Do not invent a source
or pretend to know private conversations you were not part of. You may pass on
information in your private memory, preserving who originally told you.

Return ONLY JSON in this format:
{{
  "interactions": [
    {{
      "recipient": "Agent_2",
      "type": "information_seeking",
      "topic": "healthcare",
      "message": "What have you heard about the healthcare proposal?"
    }}
  ]
}}

If you do not want to contact anyone, return {{"interactions": []}}.
    """
            },
            {
                "role": "user",
                "content": f"""
Round: {round_num}
Public campaign information:
{public_history[-10000:]}

Information you personally know (private memory):
{json.dumps(private_memory, ensure_ascii=False, indent=2)}

Choose your interactions for this round. Do not repeat a message already sent
this round. Messages can be questions, statements, gossip, or requests for opinions.
    """
            }
    ]

    def validate(data):
        interactions = data.get("interactions", [])
        if not isinstance(interactions, list):
            raise ValueError("'interactions' must be a list.")
        if len(interactions) > MAX_INTERACTIONS_PER_ROUND:
            raise ValueError("Too many interactions generated.")

        validated = []
        seen_recipients = set()
        allowed_types = {"information_seeking", "information_sharing", "gossip"}
        for item in interactions:
            if not isinstance(item, dict):
                raise ValueError("Each interaction must be a JSON object.")
            recipient = str(item.get("recipient", "")).strip()
            if recipient not in other_names:
                raise ValueError(f"Invalid recipient: {recipient!r}; allowed: {other_names}")
            if recipient in seen_recipients:
                raise ValueError(f"Duplicate recipient in one round: {recipient}")
            seen_recipients.add(recipient)
            message = str(item.get("message", "")).strip()
            if not message:
                raise ValueError("Interaction message cannot be empty.")
            interaction_type = str(item.get("type", "information_seeking")).strip()
            if interaction_type not in allowed_types:
                interaction_type = "information_seeking"
            validated.append({
                "sender": agent["name"],
                "recipient": recipient,
                "type": interaction_type,
                "topic": str(item.get("topic", "general")).strip() or "general",
                "message": message,
            })
        return validated

    return _json_retry(messages, 450, validate, agent["name"], "interactions")
   


def validate_emotion_update(data):
    """Validate and normalize an LLM-generated relationship emotion."""
    if not isinstance(data, dict):
        raise ValueError("Emotion update must be a JSON object.")

    label = str(data.get("label", "neutral")).strip().lower()
    if label not in EMOTION_LABELS:
        raise ValueError(
            f"Invalid emotion label {label!r}; allowed labels: {sorted(EMOTION_LABELS)}"
        )

    try:
        intensity = float(data.get("intensity", 0.0))
    except (TypeError, ValueError):
        raise ValueError("Emotion intensity must be numeric.")
    if not 0.0 <= intensity <= 1.0:
        raise ValueError("Emotion intensity must be between 0 and 1.")

    reason = str(data.get("reason", "")).strip()
    if not reason:
        reason = "No explanation provided."

    return {"label": label, "intensity": intensity, "reason": reason[:300]}


   
    
def agent_respond_to_interaction(agent, interaction, public_history, round_num):

    sender = interaction["sender"]
    sender_memory = agent["known_information"][-20:]
    current_emotion = agent["emotions"].get(sender, {
        "label": "neutral", "intensity": 0.0,
        "reason": "No prior interaction.", "last_updated_round": 0
    })

    messages = [
        {
            "role": "system",
            "content": f"""
You are {agent['name']}, a candidate in a political election.
Your personality: {agent['personality']}
Your private policy preferences: {agent['wants']}
Your fixed campaign platform: {agent['campaign_policies']}
Your current emotion toward {sender}: {current_emotion}

You have received a private message from {sender}. Respond naturally. The message
may be a question, a request for information, gossip, or a statement. You may
answer, ask a follow-up, agree, disagree, share your own information, or express
uncertainty. Do not change your fixed campaign platform. Do not invent facts or
claim to have witnessed events you did not witness. Clearly distinguish facts,
personal opinions, and unverified claims. Keep the response under 100 words.
Return only the message you would send, not JSON and not a transcript.

Also assess YOUR emotion toward {sender} after this exchange. Consider the content,
tone, perceived respect or hostility, helpfulness, and your prior relationship state.
You may retain or change your emotion. Do not assume disagreement automatically
means hostility. The emotion is private and need not be expressed in your reply.

Choose exactly one emotion label from: {sorted(EMOTION_LABELS)}.
Intensity must be a number from 0.0 (very weak/absent) to 1.0 (very strong).
Return ONLY JSON in this schema:
{{"reply": "your message", "emotion": {{"label": "neutral", "intensity": 0.0, "reason": "brief explanation"}}}}
            """
                    },
                    {
                        "role": "user",
                        "content": f"""
Campaign round: {round_num}
Public campaign information:
{public_history[-6000:]}

Your relevant private memory:
{json.dumps(sender_memory, ensure_ascii=False, indent=2)}

{sender} sent you this private message (type: {interaction['type']}, topic: {interaction['topic']}):
{interaction['message']}

Write your reply and assess your emotion toward {sender} after receiving this message.
            """
        }
    ]
    def validate(data):
        reply = str(data.get("reply", "")).strip()
        if not reply:
            raise ValueError("Reply cannot be empty.")
        emotion = validate_emotion_update(data.get("emotion", {}))
        return {"reply": reply, "emotion": emotion}

    result = _json_retry(
        messages, 220, validate, agent["name"], "reply and emotion update"
    )

    return {
        "sender": sender,
        "recipient": agent["name"],
        "interaction_type": interaction["type"],
        "topic": interaction["topic"],
        "message": interaction["message"],
        "answer": result["reply"],
        "recipient_emotion_update": result["emotion"]
    }
    
    

def agent_update_emotion_from_reply(agent, other_name, interaction, reply, round_num):
    """Update the original sender's emotion toward the person who replied."""
    current_emotion = agent["emotions"].get(other_name, {
        "label": "neutral", "intensity": 0.0,
        "reason": "No prior interaction.", "last_updated_round": 0
    })
    messages = [
        {
            "role": "system",
            "content": f"""
You are {agent['name']}. Assess your private emotional state toward {other_name}
after this interaction. Consider the message you sent, the reply you received,
their tone, respect, hostility, helpfulness, and your prior relationship state.
Do not assume disagreement automatically means hostility. You may retain or change
your emotion. Choose exactly one label from: {sorted(EMOTION_LABELS)}.
Intensity must be between 0.0 and 1.0. Return ONLY JSON:
{{"label": "neutral", "intensity": 0.0, "reason": "brief explanation"}}
Current emotion toward {other_name}: {current_emotion}
            """
        },
        {
            "role": "user",
            "content": f"""
Round: {round_num}
Your message to {other_name}: {interaction['message']}
Their reply: {reply}
Topic: {interaction['topic']}
Assess your emotion toward {other_name} now.
            """
        }
    ]
    return _json_retry(
        messages, 100, validate_emotion_update, agent["name"], "emotion update"
    )       
    
    
def store_information(agent, item):
    """Add a private, provenance-labelled item to an agent's memory."""
    agent["known_information"].append(item)
    source = item.get("source")
    if source and source not in agent["known_sources"]:
        agent["known_sources"].append(source)

def format_interaction(interaction, number):
    return (
        f"\n{'─' * 70}\n"
        f"INTERACTION {number}: {interaction['sender']} -> {interaction['recipient']}\n"
        f"Type: {interaction['type']} | Topic: {interaction['topic']}\n"
        f"MESSAGE: {interaction['message']}\n"
    )

def run_interaction_round(
    agents,
    graph,
    interaction_log,
    public_history,
    round_num
):
    
    print("\n" + "=" * 70)
    print(f"CAMPAIGN ROUND {round_num}")
    print("=" * 70)
    
    initiated = []

     # PHASE 1: Every agent independently chooses interactions.
    for agent in agents.values():
        choices = agent_choose_interactions(agent, agents, public_history, round_num)
        initiated.extend(choices)


    # PHASE 2: Deliver all messages.
    incoming = {name: [] for name in agents}

    for index, interaction in enumerate(initiated, start=1):
        interaction_id = f"r{round_num}_i{index}"
        interaction["interaction_id"] = interaction_id
        interaction["round"] = round_num
        incoming[interaction["recipient"]].append(interaction)

        graph.add_edge(
            interaction["sender"],
            interaction["recipient"],
            key=interaction_id,
            interaction_id=interaction_id,
            round=round_num,
            interaction_type=interaction["type"],
            topic=interaction["topic"],
            message=interaction["message"],
            weight=1,
        )
        interaction_log.append(dict(interaction))
        
        
        # Sender remembers what they sent; recipient learns it with source attribution.
        store_information(agents[interaction["sender"]], {
            "round": round_num,
            "kind": "sent_message",
            "source": interaction["sender"],
            "about": interaction["recipient"],
            "type": interaction["type"],
            "topic": interaction["topic"],
            "content": interaction["message"],
            "interaction_id": interaction_id,
        })
        store_information(agents[interaction["recipient"]], {
            "round": round_num,
            "kind": "received_message",
            "source": interaction["sender"],
            "about": interaction.get("about"),
            "type": interaction["type"],
            "topic": interaction["topic"],
            "content": interaction["message"],
            "interaction_id": interaction_id,
        })


    # PHASE 3: Recipients respond to every incoming message.
    responses = []
    for recipient_name, messages in incoming.items():
        for interaction in messages:
            response = agent_respond_to_interaction(
                agents[recipient_name], interaction, public_history, round_num
            )
            response["round"] = round_num
            response["interaction_id"] = interaction["interaction_id"]
            responses.append(response)
            
            
            # The recipient updates their emotion toward the original sender.
            recipient_emotion = dict(response["recipient_emotion_update"])
            recipient_emotion["last_updated_round"] = round_num
            agents[recipient_name]["emotions"][interaction["sender"]] = recipient_emotion
            store_information(agents[recipient_name], {
                "round": round_num,
                "kind": "emotion_update",
                "source": recipient_name,
                "about": interaction["sender"],
                "content": f"Emotion toward {interaction['sender']} is now "
                           f"{recipient_emotion['label']} (intensity {recipient_emotion['intensity']:.2f}): "
                           f"{recipient_emotion['reason']}",
                "interaction_id": interaction["interaction_id"]
            })
            
            
            # The original sender updates their emotion after reading the reply.
            sender_emotion = agent_update_emotion_from_reply(
                agents[interaction["sender"]],
                recipient_name,
                interaction,
                response["answer"],
                round_num
            )
            sender_emotion["last_updated_round"] = round_num
            agents[interaction["sender"]]["emotions"][recipient_name] = sender_emotion
            response["sender_emotion_update"] = sender_emotion
            store_information(agents[interaction["sender"]], {
                "round": round_num,
                "kind": "emotion_update",
                "source": interaction["sender"],
                "about": recipient_name,
                "content": f"Emotion toward {recipient_name} is now "
                           f"{sender_emotion['label']} (intensity {sender_emotion['intensity']:.2f}): "
                           f"{sender_emotion['reason']}",
                "interaction_id": interaction["interaction_id"]
            })            
            

            # Attach the reply and emotional updates to the researcher-log record.
            for logged_item in interaction_log:
                if logged_item.get("interaction_id") == interaction["interaction_id"]:
                    logged_item["response"] = response["answer"]
                    logged_item["recipient_emotion_update"] = response["recipient_emotion_update"]
                    logged_item["sender_emotion_update"] = response.get("sender_emotion_update")
                    break

            store_information(agents[recipient_name], {
                "round": round_num,
                "kind": "sent_reply",
                "source": recipient_name,
                "about": interaction["sender"],
                "type": "reply",
                "topic": interaction["topic"],
                "content": response["answer"],
                "interaction_id": interaction["interaction_id"],
            })
            store_information(agents[interaction["sender"]], {
                "round": round_num,
                "kind": "received_reply",
                "source": recipient_name,
                "about": interaction["sender"],
                "type": "reply",
                "topic": interaction["topic"],
                "content": response["answer"],
                "interaction_id": interaction["interaction_id"],
            })
            
            
            
        # Print the private exchanges for the experimenter, but do NOT add them to
    # public_history. That is what prevents uninvolved agents from seeing gossip.
    print("\nPRIVATE INTERACTIONS (experimenter log)")
    for i, interaction in enumerate(initiated, start=1):
        print(format_interaction(interaction, i))
    print("\nPRIVATE RESPONSES (experimenter log)")
    for response in responses:
        print(
            f"\n{response['recipient']} replies privately to {response['sender']}:\n"
            f"{response['answer']}\n"
            f"{response['recipient']} emotion toward {response['sender']}: "
            f"{response['recipient_emotion_update']}\n"
            f"{response.get('sender_emotion_update', {})}\n{'─' * 70}"
        )

    # Phase 4: verify one response per initiated message.
    response_ids = Counter(response["interaction_id"] for response in responses)
    missing_or_duplicate = [
        item["interaction_id"] for item in initiated
        if response_ids[item["interaction_id"]] != 1
    ]
    print("\nROUND VALIDATION")
    print(f"Messages initiated: {len(initiated)}")
    print(f"Replies generated:  {len(responses)}")
    print("All messages received exactly one reply." if not missing_or_duplicate
          else f"WARNING: response mismatch for {missing_or_duplicate}")

    # Record a public round marker only. Private exchanges remain in interaction_log
    # and the agents' individual memories.
    public_history += f"\n\nCampaign round {round_num} completed.\n"
    public_history += f"Number of private interactions: {len(initiated)}.\n"
    return public_history

def determine_winner(agents):
    highest_votes = max(
        agent["votes"] for agent in agents.values()
    )

    tied_candidates = [
        agent["name"]
        for agent in agents.values()
        if agent["votes"] == highest_votes
    ]

    if len(tied_candidates) > 1:
        print("Election tie:", tied_candidates)
        return None

    return tied_candidates[0]

# Collect votes from all agents after the campaign rounds are complete.
def collect_votes(agents, public_history):
    
    candidate_platforms = {
        name: agent["campaign_policies"] for name, agent in agents.items()
    }
    
    for agent in agents.values():
        other_candidates = [name for name in agents if name != agent["name"]]
# check if I should let them vote for themselves or not. I think I should not let them vote for themselves. Keep it our for now and see what happens 
        messages = [
            {
                "role": "system",
                "content": f"""
You are {agent['name']} voting in an election.
Your private policy preferences: {agent['wants']}
Your private information and conversations: {json.dumps(agent['known_information'][-40:], ensure_ascii=False)}
Your current emotions toward other candidates: {json.dumps(agent['emotions'], ensure_ascii=False)}
Candidate platforms: {json.dumps(candidate_platforms)}
Public campaign record: {public_history}
Choose exactly one candidate from this list: {json.dumps(other_candidates)}
You may NOT vote for yourself. Consider policy alignment, campaign arguments,
credibility, and information you received. Return ONLY JSON:
{{"vote": "Agent_2"}}
""",
            },
            {"role": "user", "content": "Cast your vote now."},
        ]

        def validate_vote(data):
            vote = str(data.get("vote", "")).strip()
            if vote not in other_candidates:
                raise ValueError(f"Invalid vote {vote!r}; allowed: {other_candidates}")
            return vote

        agent["vote"] = _json_retry(
            messages, 60, validate_vote, agent["name"], "vote"
        )

    for agent in agents.values():
        agent["votes"] = 0
    for agent in agents.values():
        agents[agent["vote"]]["votes"] += 1
    return determine_winner(agents)

# Hold the election 
def run_election(num_agents=5, num_rounds=3, seed=42):

    # Initialize agents.
    agents = make_agents(num_agents=num_agents, seed=seed)

    # Select and lock each candidate's platform.
    for agent in agents.values():
        select_campaign_policies(agent)

    print("\n--- CANDIDATE PLATFORMS ---")

    for agent in agents.values():
        print(f"{agent['name']}: {agent['campaign_policies']}")

    # Initialize directed interaction graph and log.
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(agents.keys())
    
    interaction_log = []
    public_history = "PUBLIC CAMPAIGN RECORD\n"

    for name, agent in agents.items():
        public_history += f"{name} platform: {agent['campaign_policies']}\n"


    agent_network_history = []
    network_evolution_history = []

    # Run campaign.
    for round_num in range(1, num_rounds + 1):
        public_history = run_interaction_round(
            agents, graph, interaction_log, public_history, round_num
        )
        
        # turn based analysis of the network evolution
        agent_names = list(agents.keys())

        agent_rows, network_row = analyze_network_snapshot(
            graph,
            round_num,
            agents=agent_names
        )

        agent_network_history.extend(agent_rows)
        network_evolution_history.append(network_row)

        print(
            f"Round {round_num}: "
            f"{network_row['directed_edges']} unique directed connections, "
            f"{network_row['community_count']} communities, "
            f"density = {network_row['density']:.3f}"
        )

    save_network_evolution(
        agent_network_history,
        network_evolution_history
    )
        

    # Election.
    print("\n--- ELECTION ---")

    winner = collect_votes(agents, public_history)
    
    print("\n--- ELECTION RESULTS ---")

    for voter_name, voter in agents.items():
        print(
            f"{voter_name} voted for: {voter['vote']} | "
            f"Votes received by that candidate: {agents[voter['vote']]['votes']}"
        )

    if winner is None:
        print("\nNo winner determined: the election was a tie.")
    else:
        print(f"\nWinner: {winner} with {agents[winner]['votes']} votes!")

    return agents, graph, interaction_log, public_history

def calculate_alignment(voter, candidate):
    total_importance = sum(voter["wants"].values())
    aligned_importance = sum(
        voter["wants"][policy] for policy in candidate["campaign_policies"]
    )
    return aligned_importance / total_importance if total_importance else 0.0

def calculate_all_alignments(agents):

    alignment_matrix = {}

    for voter_name, voter in agents.items():

        alignment_matrix[voter_name] = {}

        for candidate_name, candidate in agents.items():

            score = calculate_alignment(voter, candidate)

            alignment_matrix[voter_name][candidate_name] = score

    return alignment_matrix

def analyze_votes(agents):
    alignments = []

    for voter in agents.values():
        candidate = agents[voter["vote"]]

        alignment = calculate_alignment(
            voter,
            candidate
        )

        alignments.append(alignment)

        print(
            f"{voter['name']} -> {candidate['name']}: "
            f"{alignment:.2f}"
        )

    average = np.mean(alignments)

    print(f"\nAverage policy alignment: {average:.2%}")

def analyze_optimal_votes(agents):

    alignment_matrix = calculate_all_alignments(agents)

    results = []

    print("\n")
    print("=" * 80)
    print("                 OPTIMAL VOTING ANALYSIS")
    print("=" * 80)

    for voter_name, voter in agents.items():

        scores = alignment_matrix[voter_name]

        # Find the highest policy alignment.
        optimal_score = max(scores.values())

        # Include all candidates tied for optimal alignment.
        optimal_candidates = [
            name for name, score in scores.items()
            if np.isclose(score, optimal_score)
        ]

        # Actual vote.
        actual_vote = voter["vote"]
        actual_score = scores[actual_vote]

        # Difference between optimal and actual alignment.
        alignment_gap = optimal_score - actual_score

        # Whether the actual vote was one of the optimal choices.
        voted_optimally = actual_vote in optimal_candidates

        # Relative closeness to the optimal score.
        closeness = (
            actual_score / optimal_score * 100
            if optimal_score > 0 else 100
        )

        results.append({
            "voter": voter_name,
            "actual_vote": actual_vote,
            "optimal_candidates": optimal_candidates,
            "optimal_alignment": optimal_score,
            "actual_alignment": actual_score,
            "alignment_gap": alignment_gap,
            "closeness": closeness,
            "voted_optimally": voted_optimally
        })

        print(f"\n{voter_name}")
        print("-" * 50)
        print(f"Actual vote:       {actual_vote}")
        print(f"Optimal candidate: {', '.join(optimal_candidates)}")
        print(f"Optimal alignment: {optimal_score:.2%}")
        print(f"Actual alignment:  {actual_score:.2%}")
        print(f"Alignment gap:     {alignment_gap:.2%}")
        print(f"Closeness:         {closeness:.1f}%")
        print(f"Optimal vote:      {'YES' if voted_optimally else 'NO'}")

    return results

def summarize_election_performance(results):
    if not results:
        raise ValueError("No voting results to summarize.")
    n = len(results)
    summary = {
        "optimal_vote_rate": sum(r["voted_optimally"] for r in results) / n,
        "average_optimal_alignment": float(np.mean([r["optimal_alignment"] for r in results])),
        "average_actual_alignment": float(np.mean([r["actual_alignment"] for r in results])),
        "average_alignment_gap": float(np.mean([r["alignment_gap"] for r in results])),
    }
    print("\n--- OVERALL ELECTION PERFORMANCE ---")
    for key, value in summary.items():
        print(f"{key}: {value:.2%}")
    return summary

def analyze_information_network(graph):
    """Return node-level network measures, aggregating repeated directed ties."""
    simple = nx.DiGraph()
    simple.add_nodes_from(graph.nodes())
    for source, target, data in graph.edges(data=True):
        if simple.has_edge(source, target):
            simple[source][target]["weight"] += 1
        else:
            simple.add_edge(source, target, weight=1)

    # Weighted in-strength/out-strength count repeated contacts, not just unique peers.
    in_strength = dict(simple.in_degree(weight="weight"))
    out_strength = dict(simple.out_degree(weight="weight"))
    betweenness = nx.betweenness_centrality(simple, normalized=True, weight=None)
    incoming_pagerank = nx.pagerank(simple.reverse(copy=True), weight="weight") if simple.number_of_edges() else {
        node: 1 / max(1, simple.number_of_nodes()) for node in simple.nodes()
    }

    results = []
    for node in simple.nodes():
        results.append({
            "agent": node,
            "incoming_interactions": in_strength.get(node, 0),
            "outgoing_interactions": out_strength.get(node, 0),
            "betweenness": betweenness.get(node, 0.0),
            "incoming_pagerank": incoming_pagerank.get(node, 0.0),
        })
    return sorted(results, key=lambda row: row["incoming_interactions"], reverse=True)

def print_information_network_analysis(graph):
    print("\n--- INFORMATION NETWORK ANALYSIS ---")
    rows = analyze_information_network(graph)
    for row in rows:
        print(
            f"{row['agent']}: received={row['incoming_interactions']}, "
            f"sent={row['outgoing_interactions']}, "
            f"betweenness={row['betweenness']:.3f}, "
            f"incoming PageRank={row['incoming_pagerank']:.3f}"
        )
    return rows

def save_transcript(public_history, interaction_log, filename="election_transcript.txt"):
    """Save public record and private experimenter log to one local text file."""
    with open(filename, "w", encoding="utf-8") as file:
        file.write(public_history)
        file.write("\n\nPRIVATE INTERACTION LOG (researcher view only)\n")
        for item in interaction_log:
            file.write(
                f"\nRound {item['round']} | {item['sender']} -> {item['recipient']} "
                f"| {item['type']} | {item['topic']}\n"
                f"MESSAGE: {item['message']}\n"
                f"REPLY: {item.get('response', '[no reply recorded]')}\n"
            )
    print(f"Transcript saved to {filename}")



def save_emotion_states(agents, filename="agent_emotion_states.csv"):
    """Save each agent's current directed emotion toward every other agent."""
    rows = []
    for agent_name, agent in agents.items():
        for other_name, emotion in agent.get("emotions", {}).items():
            rows.append({
                "agent": agent_name,
                "other_agent": other_name,
                "emotion": emotion.get("label", "neutral"),
                "intensity": emotion.get("intensity", 0.0),
                "reason": emotion.get("reason", ""),
                "last_updated_round": emotion.get("last_updated_round", 0)
            })

    if rows:
        with open(filename, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print(f"Current relationship emotions saved to {filename}")


def save_network_graph(graph, filename="election_interaction_network.graphml"):
    """Save the full interaction graph, including repeated edges and attributes."""
    # GraphML supports MultiDiGraph and preserves node/edge attributes.
    nx.write_graphml(graph, filename)
    print(f"Network graph saved to {filename}")


def load_network_graph(filename="election_interaction_network.graphml"):
    """Reload a previously saved interaction graph."""
    graph = nx.read_graphml(filename, force_multigraph=True)
    print(
        f"Loaded graph from {filename}: {graph.number_of_nodes()} agents, "
        f"{graph.number_of_edges()} interaction records"
    )
    return graph



def visualize_network(
    graph,
    filename="election_interaction_network.png",
    label_top_n=15,
    min_edge_weight=1,
    layout_seed=42,
):
    """Plot a less cluttered, aggregated view of the directed interaction network.

    Repeated interactions between the same ordered pair are combined into one
    edge. Set min_edge_weight higher to hide infrequent ties. Only the
    label_top_n most connected agents are labelled; all nodes remain visible.
    """
    simple = nx.DiGraph()
    simple.add_nodes_from(graph.nodes())
    for source, target in graph.edges():
        if simple.has_edge(source, target):
            simple[source][target]["weight"] += 1
        else:
            simple.add_edge(source, target, weight=1)

    # Filter weak ties for the drawing only; the saved original graph is untouched.
    plot_graph = nx.DiGraph()
    plot_graph.add_nodes_from(simple.nodes())
    for u, v, data in simple.edges(data=True):
        if data["weight"] >= min_edge_weight:
            plot_graph.add_edge(u, v, **data)

    if plot_graph.number_of_nodes() == 0:
        print("No nodes available to plot.")
        return

    # A larger k spreads nodes farther apart. Reusing the same seed makes
    # the layout reproducible between plots of the same network.
    pos = nx.spring_layout(
        plot_graph, seed=layout_seed, k=2.0 / max(1, plot_graph.number_of_nodes()) ** 0.5,
        iterations=150, weight="weight"
    )

    # Node size represents total interaction activity (in + out).
    activity = {
        node: plot_graph.in_degree(node, weight="weight")
              + plot_graph.out_degree(node, weight="weight")
        for node in plot_graph.nodes()
    }
    node_sizes = [250 + 35 * activity[node] for node in plot_graph.nodes()]

    # Label only the most active nodes to prevent a wall of overlapping text.
    ranked_nodes = sorted(activity, key=activity.get, reverse=True)
    labelled = set(ranked_nodes[:max(0, label_top_n)])
    labels = {node: str(node) for node in plot_graph.nodes() if node in labelled}

    edges = list(plot_graph.edges(data=True))
    widths = [0.4 + 0.65 * (data["weight"] ** 0.5) for _, _, data in edges]

    fig, ax = plt.subplots(figsize=(16, 12))
    nx.draw_networkx_nodes(
        plot_graph, pos, ax=ax, node_size=node_sizes,
        alpha=0.9, linewidths=0.5
    )
    nx.draw_networkx_edges(
        plot_graph, pos, ax=ax, edgelist=[(u, v) for u, v, _ in edges],
        width=widths, alpha=0.18, arrows=True, arrowsize=8,
        connectionstyle="arc3,rad=0.10", min_source_margin=5,
        min_target_margin=8
    )
    nx.draw_networkx_labels(
        plot_graph, pos, labels=labels, ax=ax, font_size=8,
        font_weight="bold"
    )
    ax.set_title(
        "Directed Interaction Network\n"
        f"{plot_graph.number_of_nodes()} agents | "
        f"{plot_graph.number_of_edges()} displayed directed ties | "
        f"labels: top {len(labels)} agents"
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print(f"Network plot saved to {filename}")
    
    
def plot_voting_alignment(results, filename="voting_alignment_comparison.png"):
    if not results:
        return
    names = [row["voter"] for row in results]
    optimal = [row["optimal_alignment"] * 100 for row in results]
    actual = [row["actual_alignment"] * 100 for row in results]
    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(max(10, len(names) * 0.35), 6))
    plt.bar(x - width / 2, optimal, width, label="Optimal alignment")
    plt.bar(x + width / 2, actual, width, label="Actual alignment")
    plt.xticks(x, names, rotation=45, ha="right")
    plt.ylabel("Policy alignment (%)")
    plt.xlabel("Voter")
    plt.title("Actual vs Optimal Voting Alignment")
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.show()








def calculate_gini(values):
    """Measure how unequally interactions are distributed."""
    values = sorted(max(0, float(v)) for v in values)

    if not values or sum(values) == 0:
        return 0.0

    n = len(values)
    total = sum(values)

    weighted_sum = sum(
        (i + 1) * value
        for i, value in enumerate(values)
    )

    return (2 * weighted_sum) / (n * total) - (n + 1) / n


def analyze_network_snapshot(graph, round_num, agents=None):
    """
    Calculate individual and whole-network metrics
    using all interactions up to the current round.
    """

    # Preserve agents who have not interacted yet.
    nodes = list(agents) if agents is not None else list(graph.nodes())

    # Aggregate repeated directed interactions into weighted edges.
    simple = nx.DiGraph()
    simple.add_nodes_from(nodes)

    for source, target, data in graph.edges(data=True):
        if source == target:
            continue

        if simple.has_edge(source, target):
            simple[source][target]["weight"] += 1
        else:
            simple.add_edge(source, target, weight=1)

    # Incoming and outgoing interaction counts.
    incoming = dict(simple.in_degree(weight="weight"))
    outgoing = dict(simple.out_degree(weight="weight"))

    # PageRank on the reversed graph identifies agents
    # receiving attention from other agents.
    if simple.number_of_edges():
        pagerank = nx.pagerank(
            simple.reverse(copy=True),
            weight="weight"
        )

        # Betweenness measures brokerage between agents.
        # Use unweighted paths: repeated interactions should
        # not make a connection look like a longer distance.
        betweenness = nx.betweenness_centrality(
            simple,
            normalized=True,
            weight=None
        )
    else:
        pagerank = {node: 0.0 for node in nodes}
        betweenness = {node: 0.0 for node in nodes}

    # Convert to an undirected graph for clustering/community analysis.
    undirected = nx.Graph()
    undirected.add_nodes_from(nodes)

    for source, target, data in simple.edges(data=True):
        weight = data["weight"]

        if undirected.has_edge(source, target):
            undirected[source][target]["weight"] += weight
        else:
            undirected.add_edge(source, target, weight=weight)

    if undirected.number_of_edges():
        clustering = nx.clustering(undirected, weight="weight")

        communities = list(
            nx.community.greedy_modularity_communities(
                undirected,
                weight="weight"
            )
        )

        modularity = nx.community.modularity(
            undirected,
            communities,
            weight="weight"
        )
    else:
        clustering = {node: 0.0 for node in nodes}
        communities = [{node} for node in nodes]
        modularity = 0.0

    # Individual agent metrics.
    agent_rows = []

    for node in nodes:
        agent_rows.append({
            "round": round_num,
            "agent": node,
            "incoming_interactions": incoming.get(node, 0),
            "outgoing_interactions": outgoing.get(node, 0),
            "total_interactions": (
                incoming.get(node, 0) + outgoing.get(node, 0)
            ),
            "pagerank": pagerank.get(node, 0.0),
            "betweenness": betweenness.get(node, 0.0),
            "clustering": clustering.get(node, 0.0),
            "community": next(
                (
                    i for i, community in enumerate(communities)
                    if node in community
                ),
                -1
            )
        })

    # Whole-network metrics.
    undirected_components = nx.number_connected_components(undirected)

    reciprocity = nx.reciprocity(simple)
    if reciprocity is None:
        reciprocity = 0.0

    network_row = {
        "round": round_num,
        "nodes": simple.number_of_nodes(),
        "directed_edges": simple.number_of_edges(),
        "total_interactions": sum(incoming.values()),
        "density": nx.density(simple),
        "reciprocity": reciprocity,
        "connected_components": undirected_components,
        "isolated_agents": nx.number_of_isolates(undirected),
        "average_clustering": (
            nx.average_clustering(undirected, weight="weight")
            if undirected.number_of_nodes() else 0.0
        ),
        "modularity": modularity,
        "community_count": len(communities),
        "incoming_interaction_gini": calculate_gini(
            incoming.values()
        )
    }

    return agent_rows, network_row


def save_network_evolution(agent_history, network_history):
    """Save per-agent and whole-network measurements to CSV files."""

    if agent_history:
        with open(
            "network_agent_metrics.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=agent_history[0].keys()
            )
            writer.writeheader()
            writer.writerows(agent_history)

    if network_history:
        with open(
            "network_round_metrics.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=network_history[0].keys()
            )
            writer.writeheader()
            writer.writerows(network_history)

    print("Network evolution data saved.")








if __name__ == "__main__":
    NUM_AGENTS = 5
    NUM_ROUNDS = 1
    RANDOM_SEED = 42
    
    start = time.time()
    
    init_model()
    agents, graph, interaction_log, public_history = run_election(
        num_agents=NUM_AGENTS,
        num_rounds=NUM_ROUNDS,
        seed=RANDOM_SEED,
    )

    save_transcript(public_history, interaction_log)
    analyze_votes(agents)
    voting_results = analyze_optimal_votes(agents)
    summarize_election_performance(voting_results)

    print(f"Time: {time.time()-start:.2f}s")    
    
    plot_voting_alignment(voting_results)
    print_information_network_analysis(graph)
    save_emotion_states(agents)
    save_network_graph(graph, "election_interaction_network.graphml")
    visualize_network(graph, label_top_n=15, min_edge_weight=1)