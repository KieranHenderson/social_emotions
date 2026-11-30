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
# 
PERSONALITIES = [
    "confident and persuasive",
    # "cautious and analytical",
    "charismatic and sociable",
    # "ambitious and strategic",
    "angry, aggressive, confrontational, disrespectful, insulting",
    "dishonest, manipulative, liar, rude, self-sentered, egotistical ",
    # "arrogant and dismissive",
    # "aggressive and competitive",
    # "passive aggressive and indirect",
    # "controlling and secretive",
    # "deceitful and untrustworthy"
]


EMOTION_LABELS = {
    "neutral", "friendly", "admiring", "grateful", "amused",
    "curious", "respectful", "annoyed", "angry", "disappointed",
    "resentful", "afraid", "suspicious", "disrespected", "betrayed", "disinterested"
}

ACTION_CATEGORIES = [
    "spreading_misinformation",
    "personal_insults",
    "refusing_to_share_information",
    "respectful_disagreement",
    "helpful_information_sharing",
    "unhelpful_information_sharing",
    "disrespectful_information_request'"
]

ACTION_REPUTATION_SCORES = {
    "spreading_misinformation": 0.00,
    "personal_insults": 0.10,
    "refusing_to_share_information": 0.30,
    "respectful_disagreement": 0.80,
    "helpful_information_sharing": 0.90,
    "unhelpful_information_sharing": 0.30,
}

BLACKLISTABLE_ACTIONS = {
    "spreading_misinformation",
    "personal_insults",
    "refusing_to_share_information",
    "unhelpful_information_sharing",
}

MAX_POLICIES = 2
MAX_INTERACTIONS_PER_ROUND = 3
MAX_JSON_RETRIES = 3
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
NEGATIVE_REACTION_THRESHOLD = 0.75
BLACKLIST_THRESHOLD = 0.50
REPUTATION_LEARNING_RATE = 0.20
INITIAL_REPUTATION = 0.50

model = None
tokenizer = None



# DEFAULT PARAMETERS FOR UNDERLYING SOCIAL NETWORK
SOCIAL_NETWORK_TYPE = "watts_strogatz"  # or "erdos_renyi"
SOCIAL_NETWORK_K = 4
SOCIAL_NETWORK_REWIRE_P = 0.10
SOCIAL_NETWORK_EDGE_PROBABILITY = 0.35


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
    
def generate_response(messages, max_new_tokens=300):
    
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
        torch.manual_seed(seed)
    
    
    agents = {}

    # Shuffle and cycle the pools so that each personality and policy rank is
    # represented as evenly as possible, rather than sampling independently.
    personality_pool = list(PERSONALITIES)
    policy_pool = list(POLICIES)
    random.shuffle(personality_pool)
    random.shuffle(policy_pool)
    
    
    

    for i in range(num_agents):
        name = f"Agent_{i+1}"
        
        # evenly assign each policy an importance score from 1 to 5.
        scores = list(range(1, len(POLICIES) + 1))
        random.shuffle(scores)

        agents[name] = {
            "name": name,
            "wants": dict(zip(policy_pool, scores)),
            "personality": personality_pool[i % len(personality_pool)],
            "campaign_policies": [],
            
            # Social Information
            "known_information": [],
            "known_sources": [],
            "trust":{}, # not really implemented at the moment
            "emotions": {},
            
            # Observer-specific continuous reputation estimates about other agents.
            "reputation": {},
            "reputation_history": [],
            
            # Individual strong reactions inform the group action blacklist.
            "action_reaction_history": [],
            'action_reactions': {},
            "blacklisted_actions": [],
            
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
        agent.setdefault("action_reactions", {})
        agent.setdefault("action_reaction_history", [])
        agent.setdefault("known_blacklisted_actions", [])
        agent.setdefault("reputation", {})
        agent.setdefault("reputation_history", [])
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
        
        agent["reputation"] = {
            other: float(agent["reputation"].get(other, INITIAL_REPUTATION))
            for other in other_names
        }
        
def update_reputation(agent, target_agent, action_category, round_num, evidence_source="direct", evidence_id=None):
    
    if target_agent not in agent["reputation"]:
        return None
    
    rep_score = ACTION_REPUTATION_SCORES.get(action_category, 0.5)
    old_rep = float(agent["reputation"].get(target_agent, INITIAL_REPUTATION))
    new_rep = (1.0 - REPUTATION_LEARNING_RATE) * old_rep + REPUTATION_LEARNING_RATE * rep_score
    new_rep = min(1.0, max(0.0, new_rep))
    agent["reputation"][target_agent] = new_rep
    agent["reputation_history"].append({
        "round": round_num,
        "observer": agent["name"],
        "target": target_agent,
        "action_category": action_category,
        "behavior_score": rep_score,
        "previous_reputation": old_rep,
        "reputation": new_rep,
        "evidence_source": evidence_source,
        "evidence_id": evidence_id,
    })
    return {"before": old_rep, "after": new_rep, "behavior_score": rep_score}

# build an underlying social network for the percolation of information and reputation. This is not directly observed by the agents.
def build_social_network(agent_names, seed=42):
    n = len(agent_names)
    
    if n < 2:
        raise ValueError("At least two agents are required to build a social network.")

    if SOCIAL_NETWORK_TYPE == "erdos_renyi":
        base = nx.erdos_renyi_graph(n, SOCIAL_NETWORK_EDGE_PROBABILITY, seed=seed)
    else:
        k = min(SOCIAL_NETWORK_K, n - 1)
        if k % 2:
            k -= 1
        if k < 2:
            base = nx.path_graph(n)
        else:
            base = nx.watts_strogatz_graph(n, k, SOCIAL_NETWORK_REWIRE_P, seed=seed)
    mapping = {i: name for i, name in enumerate(agent_names)}
    return nx.relabel_nodes(base, mapping)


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

    if fallback is not None:
        print(
            f"{agent_name}: {task_name} failed after {MAX_JSON_RETRIES} attempts; "
            f"using configured fallback. Last error: {last_error}"
        )
        return validator(fallback)

    raise RuntimeError(
        f"{agent_name} could not produce valid {task_name} after "
        f"{MAX_JSON_RETRIES} attempts. Last error: {last_error}"
    )

def agent_choose_interactions(agent, agents, public_history, round_num, blacklisted_actions):
    other_names = get_other_agents(agent, agents)
    private_memory = agent["known_information"][-150:]
    
    known_blacklisted_actions = list(dict.fromkeys(
        list(blacklisted_actions) +
        list(agent.get("known_blacklisted_actions", []))
    ))
    
    messages = [
            {
                "role": "system",
                "content": f"""
You are {agent['name']}, a participant and candidate in a political election.

Personality: {agent['personality']}
Private policy preferences: {agent['wants']}
Your fixed campaign platform: {agent['campaign_policies']}

Your current emotions toward other agents: {json.dumps(agent['emotions'], ensure_ascii=False)}

Your recorded strong negative reactions to actions:
{json.dumps(agent['action_reactions'], ensure_ascii=False)}

You are part of a community in which people privately seek and share information.
Possible message types:
- information_seeking: ask about a platform, candidate, claim, or event.
- information_sharing: share something you personally observed or heard.
- gossip: share an unverified claim, rumour, or interpretation, clearly labelled as such.

Your group has identified the following actions as blacklisted:
{json.dumps(known_blacklisted_actions, ensure_ascii=False)}

Performing these actions is viewed extreamly negatively by the group.
Performing blacklisted actions harms your reputation with other agents.
You may still discuss these actions when describing past experiences
or explaining why the group considers them unacceptable.

You may only contact agents from this list:
{json.dumps(other_names)}

Do not contact yourself. You may contact the same person only once this round.
Do not claim that an unverified rumour is a confirmed fact. Do not invent a source
or pretend to know private conversations you were not part of. 
You may pass on information in your private memory, preserving who originally told you.

When relevant, you may share a negative action experience you personally had
or learned about. Clearly say whether it was your own experience or something
another agent reported. Do not claim an indirect report was your own experience.
This sharing is how other agents may independently evaluate the action.

Ensure you speak in a way that is consistent with your personality and your private policy preferences.

Return ONLY JSON in this format:
{{
    "interactions": [
        {{
            "recipient": "name of agent to contact",
            "type": "information_seeking",
            "topic": "topic of the message",
            "message": "message content"
        }}
    ]
}}

The interactions value must always be a JSON array.
Every array element must be one complete interaction object.
Do not add extra braces or nested objects.

You may initiate 0 to {MAX_INTERACTIONS_PER_ROUND} interactions this round.
The interactions array must not contain more than
{MAX_INTERACTIONS_PER_ROUND} objects.

If you do not want to contact anyone, return {{"interactions": []}}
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

Choose your interactions for this round
Do not repeat a message already sent this round. 
Messages can be questions, statements, gossip, or requests for opinions.
Make your messages natural and consistent with your personality.
    """
            }
    ]

    def validate(data):
        
        if not isinstance(data, dict):
            raise ValueError("The response must be a JSON object.")
        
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

    return _json_retry(
        messages,
        500,
        validate,
        agent["name"],
        "interactions",
        fallback={"interactions": []},
    )
   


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

def validate_action_reaction(data, default_actor=None, valid_actors=None):
    # Validate and normalize an LLM-generated action reaction assessment
    if not isinstance(data, dict):
        raise ValueError("Action reaction must be a JSON object.")

    action_category = str(data.get("action_category", "unknown")).strip()
    if action_category not in ACTION_CATEGORIES:
        raise ValueError(
            f"Invalid action category {action_category!r}; allowed categories: {sorted(ACTION_CATEGORIES)}"
        )

    try:
        negative_intensity = float(data.get("negative_intensity", 0.0))
    except (TypeError, ValueError):
        raise ValueError("Negative intensity must be numeric.")
    if not 0.0 <= negative_intensity <= 1.0:
        raise ValueError("Negative intensity must be between 0 and 1.")

    reason = str(data.get("reason", "")).strip()
    if not reason:
        reason = "No explanation provided."
        
    experience_source = str(data.get("experience_source", "direct")).strip().lower()
    if experience_source not in {"direct", "indirect"}:
        raise ValueError("experience_source must be 'direct' or 'indirect'.")
    
    action_actor = str(data.get("action_actor", default_actor or "unknown")).strip()
    if valid_actors is not None and action_actor not in valid_actors and action_actor != "unknown":
        raise ValueError(f"Unknown action_actor {action_actor!r}; expected one of {sorted(valid_actors)}")
    
    return {
        "action_category": action_category,
        "negative_intensity": negative_intensity,
        "experience_source": experience_source,
        "action_actor": action_actor,
        "reason": reason[:300]
    }


def record_action_reaction(
    agent,
    action_category,
    intensity,
    source,
    round_num,
    action_actor=None
):
    
    # Preserve the complete observation stream, including weak reactions.
    agent["action_reaction_history"].append({
        "observer": agent["name"],
        "action_category": action_category,
        "intensity": float(intensity),
        "source": source,
        "round": round_num,
        "action_actor": action_actor
    })
    
    if intensity < NEGATIVE_REACTION_THRESHOLD:
        return

    # retain the strongest observed reaction for each action category
    previous = agent["action_reactions"].get(action_category)
    if previous is None or intensity > previous.get("intensity", 0.0):
        agent["action_reactions"][action_category] = {
            "intensity": float(intensity),
            "source": source,
            "round": round_num,
            "action_actor": action_actor
        }

    # structured private memory can be relayed in later interactions
    store_information(agent, {
        "round": round_num,
        "kind": "negative_action_experience",
        "source": agent["name"],
        "action_category": action_category,
        "reaction_intensity": float(intensity),
        "action_actor": action_actor,
        "experience_source": source,
        "content": (
            f"{source.title()} experience/reaction concerning "
            f"{action_category}; own negative intensity {intensity:.2f}."
        )
    })
    
def agent_respond_to_interaction(agent, interaction, public_history, round_num):

    sender = interaction["sender"]
    sender_memory = agent["known_information"][-150:]
    current_emotion = agent["emotions"].get(sender, {
        "label": "neutral", "intensity": 0.0,
        "reason": "No prior interaction.", "last_updated_round": 0
    })

    messages = [
    {
        "role": "system",
        "content": f"""
You are {agent['name']}, a candidate in a political election.

## 1. Your identity and context
- Personality: {agent['personality']}
- Private policy preferences: {agent['wants']}
- Fixed campaign platform: {agent['campaign_policies']}
- Current emotion toward {sender}: {current_emotion}

Stay consistent with your personality and private policy preferences.
Your campaign platform is fixed and must not change.

## 2. Respond to the incoming message

Write a natural reply to {sender}.

You may answer questions, ask follow-up questions, agree, disagree,
share information, express opinions, or acknowledge uncertainty.

Rules:
- Keep your reply under 100 words.
- Do not invent facts or claim firsthand knowledge you do not have.
- Distinguish facts, opinions, and unverified claims.
- Your reply should reflect your personality and policy preferences.

## 3. Update your emotion toward the sender

Assess how you feel toward {sender} AFTER receiving their message.

Consider:
- The message's content and tone.
- Whether the sender was respectful, hostile, helpful, or dismissive.
- Your prior relationship and current emotional state.

Choose exactly ONE emotion label from:
{sorted(EMOTION_LABELS)}

Set intensity between 0.0 (absent or very weak) and 1.0 (very strong).

Rules:
- You may retain or change your previous emotion.
- Disagreement does not automatically indicate hostility.
- Do not confuse your opinion of the sender with your assessment
  of their behaviour.
- This emotion is private and does not need to appear in your reply.

Provide a brief reason for your assessment.

## 4. Classify the behaviour in the incoming message

Independently assess the behaviour performed or described in the
incoming message.

Choose exactly ONE action_category from the following list.
Use the exact spelling provided:

{ACTION_CATEGORIES}

IMPORTANT CLASSIFICATION RULES:

A. Behaviour, not interaction type
Classify the actual behaviour, NOT the type of interaction.

For example:
- Asking a question is not automatically helpful or harmful.
- Sharing information is not automatically helpful or harmful.
- Disagreement is not automatically a personal attack.
- "information_seeking" is an interaction type, not an action category.

B. Assess only the incoming message
- Do not assess your own reply.
- Do not assume harmful behaviour occurred.
- Do not let your personal feelings toward the sender determine
  the behaviour classification.
- If no listed behaviour meaningfully occurred, choose the closest
  category and set negative_intensity to 0.0.

C. Identify the actual actor
Determine who performed the behaviour:
- action_actor: The person who actually performed the action.
- Use the exact agent name, or "unknown" if the actor cannot
  be established.

Never attribute an action to the sender merely because they
reported or discussed it.

D. Determine the experience source

DIRECT:
You personally experienced the action or witnessed it yourself.

INDIRECT:
You learned about the action through someone else's account,
a report, gossip, or an unverified claim.

Apply these rules:
- If the sender performs an action directly toward you, classify
  it as DIRECT.
- If the sender reports another person's action, classify it as INDIRECT.
- Receiving a private message does not make the reported event DIRECT.
- The observer is always you, the recipient of the message.

E. Assess negative intensity
Set negative_intensity between 0.0 and 1.0:
- 0.0 = no meaningful negative behaviour or no negative impact.
- 1.0 = extremely severe negative behaviour.

Evaluate the behaviour itself, not your emotional reaction to it.
Do not copy another agent's assessment or emotional intensity.

Provide a brief reason explaining the category, actor, and
experience source.

## 5. Required output

Return ONLY valid JSON. Do not include Markdown, commentary,
or additional text.

Follow this exact schema:

{{
    "reply": "Your message to the sender",
    "emotion": {{
        "label": "one permitted emotion label",
        "intensity": 0.0,
        "reason": "Brief explanation"
    }},
    "action_reaction": {{
        "action_category": "one permitted action category",
        "negative_intensity": 0.0,
        "experience_source": "direct or indirect",
        "action_actor": "exact agent name or unknown",
        "reason": "Brief explanation"
    }}
}}

Ensure all JSON values have the correct types and all labels
match the permitted values exactly.
"""
    },
    {
        "role": "user",
        "content": f"""
Campaign round: {round_num}

Public campaign information:
{public_history[-6000:]}

Relevant private memory about the sender:
{json.dumps(sender_memory, ensure_ascii=False, indent=2)}

Incoming private message:
Sender: {sender}
Interaction type: {interaction['type']}
Topic: {interaction['topic']}
Message: {interaction['message']}

Generate your reply, update your emotion, and classify the
behaviour according to the system instructions.
"""
    }
]

    agent_names_for_validation = set(interaction.get("agent_names", []))

    if not agent_names_for_validation:
        agent_names_for_validation = {sender}
    
    def validate(data):
        reply = str(data.get("reply", "")).strip()
        if not reply:
            raise ValueError("Reply cannot be empty.")
        emotion = validate_emotion_update(data.get("emotion", {}))
        action_reaction = validate_action_reaction(
            data.get("action_reaction", {}),
            default_actor=sender,
            valid_actors=set(agent_names_for_validation)
        )
        return {"reply": reply, "emotion": emotion, "action_reaction": action_reaction}

    result = _json_retry(
        messages,
        500,
        validate,
        agent["name"],
        "reply and emotion update",
        fallback={
            "reply": "I cannot provide a reliable response right now.",
            "emotion": current_emotion,
            "action_reaction": {
                "action_category": "unhelpful_information_sharing",
                "negative_intensity": 0.0,
                "experience_source": "direct",
                "action_actor": sender,
                "reason": "No valid assessment was generated after retries.",
            },
        },
    )

    return {
        "sender": sender,
        "recipient": agent["name"],
        "interaction_type": interaction["type"],
        "topic": interaction["topic"],
        "message": interaction["message"],
        "answer": result["reply"],
        "recipient_emotion_update": result["emotion"],
        "action_reaction": result["action_reaction"]
    }
    
    
def agent_assess_reply_action(observer, actor, reply, topic, round_num):
    # the original agnet evaluates the reply from the recipient of their message


    messages = [
        {
            "role": "system",
            "content": f"""
You are {observer['name']}.

You have just received a reply from {actor}.

Evaluate ONLY the behaviour performed by {actor}
in their reply.

You are the observer. {actor} is the action actor.

Assess whether the reply contains any of these actions:
{ACTION_CATEGORIES}

Do not confuse disagreement with a personal insult.
Do not invent harmful behaviour.
If no listed action occurred, choose the closest category
and set negative_intensity to 0.

Because you directly received and read this reply,
experience_source must be "direct".

The action_actor MUST be "{actor}".
Do not identify yourself as the action actor.

Return ONLY JSON:
{{
    "action_category": "category",
    "negative_intensity": 0.0,
    "experience_source": "direct",
    "action_actor": "{actor}",
    "reason": "brief explanation"
}}
"""
        },
        {
            "role": "user",
            "content": f"""
Round: {round_num}
Topic: {topic}

Reply written by {actor}:
{reply}

Evaluate {actor}'s behaviour from your perspective.
"""
        }
    ]

    def validate(data):
        result = validate_action_reaction(
            data,
            default_actor=actor,
            valid_actors={actor, observer["name"]}
        )

        # The actor is known from the actual interaction,
        # so do not let the LLM change the attribution.
        result["action_actor"] = actor
        result["experience_source"] = "direct"

        return result

    return _json_retry(
        messages,
        300,
        validate,
        observer["name"],
        "reply action assessment",
        fallback={
            "action_category": "unhelpful_information_sharing",
            "negative_intensity": 0.0,
            "experience_source": "direct",
            "action_actor": actor,
            "reason": "No valid assessment was generated after retries.",
        },
    )
    

def agent_update_emotion_from_reply(agent, other_name, interaction, reply, round_num):
    # update senders private emotion toward the recipient after reading their reply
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
        messages,
        500,
        validate_emotion_update,
        agent["name"],
        "emotion update",
        fallback=current_emotion,
    )       
    
    
def store_information(agent, item):
    # Add private information to the agents memory
    agent["known_information"].append(item)
    source = item.get("source")
    if source and source not in agent["known_sources"]:
        agent["known_sources"].append(source)

def format_interaction(interaction, number):
    state_updates = interaction.get("state_updates", {})
    recipient_update = state_updates.get("recipient_emotion", {})
    sender_update = state_updates.get("sender_emotion", {})
    
    
    incoming_update = state_updates.get(
        "incoming_action_reaction", {}
    )
    reply_update = state_updates.get(
        "reply_action_reaction", {}
    )

    def format_emotion(emotion):
        if not emotion:
            return "not recorded"
        return (
            f"{emotion.get('label', 'N/A')} "
            f"(intensity {emotion.get('intensity', 0.0):.2f}; "
            f"round {emotion.get('last_updated_round', 'N/A')}): "
            f"{emotion.get('reason', 'No explanation provided.')}"
        )

    def format_action_state(state):
        if not state:
            return "no stored reaction"
        return (
            f"intensity {state.get('intensity', 0.0):.2f}, "
            f"source {state.get('source', 'N/A')}, "
            f"round {state.get('round', 'N/A')}"
        )
        
    def format_action_assessment(update, heading):
        assessment = update.get("assessment", {})

        if not assessment:
            return (
                f"{heading}:\n"
                f"  No assessment recorded.\n"
            )

        observer = update.get("observer", "N/A")
        actor = update.get("actor", "N/A")

        before = update.get("before")
        after = update.get("after")

        return (
            f"{heading}:\n"
            f"  Observer: {observer}\n"
            f"  Action actor: {actor}\n"
            f"  Category: "
            f"{assessment.get('action_category', 'N/A')}\n"
            f"  Negative intensity: "
            f"{assessment.get('negative_intensity', 0.0):.2f}\n"
            f"  Experience source: "
            f"{assessment.get('experience_source', 'N/A')}\n"
            f"  Reason: "
            f"{assessment.get('reason', 'N/A')}\n"
            f"  Stored reaction (before -> after):\n"
            f"    {format_action_state(before)}\n"
            f"    -> {format_action_state(after)}\n"
        )

    return (
        f"\n{'─' * 70}\n"
        f"INTERACTION {number} | "
        f"ID: {interaction.get('interaction_id', 'N/A')} "
        f"| Round: {interaction.get('round', 'N/A')}\n"

        f"{interaction.get('sender', 'N/A')} -> "
        f"{interaction.get('recipient', 'N/A')} "
        f"| Type: {interaction.get('type', 'N/A')} "
        f"| Topic: {interaction.get('topic', 'N/A')}\n"

        f"QUESTION / MESSAGE:\n"
        f"{interaction.get('message', '[no message recorded]')}\n"

        f"REPLY:\n"
        f"{interaction.get('response', '[no reply recorded]')}\n"

        f"RECIPIENT EMOTION toward "
        f"{interaction.get('sender', 'N/A')} "
        f"(before -> after receiving message):\n"
        f"  {format_emotion(recipient_update.get('before'))}\n"
        f"  -> {format_emotion(recipient_update.get('after'))}\n"

        f"SENDER EMOTION toward "
        f"{interaction.get('recipient', 'N/A')} "
        f"(before -> after reading reply):\n"
        f"  {format_emotion(sender_update.get('before'))}\n"
        f"  -> {format_emotion(sender_update.get('after'))}\n"

        f"{format_action_assessment(incoming_update,'INCOMING MESSAGE ACTION ASSESSMENT')}"

        f"{format_action_assessment(reply_update,'REPLY ACTION ASSESSMENT')}"
    )

def run_interaction_round(
    agents,
    graph,
    interaction_log,
    public_history,
    round_num,
    blacklisted_actions
):
    
    print("\n" + "=" * 70)
    print(f"CAMPAIGN ROUND {round_num}")
    print("=" * 70)
    
    initiated = []

     # PHASE 1: Every agent independently chooses interactions.
    for agent in agents.values():
        choices = agent_choose_interactions(agent, agents, public_history, round_num, blacklisted_actions)
        initiated.extend(choices)


    # PHASE 2: Deliver all messages.
    incoming = {name: [] for name in agents}

    interaction_records = {}
    for index, interaction in enumerate(initiated, start=1):
        interaction_id = f"r{round_num}_i{index}"
        interaction["interaction_id"] = interaction_id
        interaction["round"] = round_num
        interaction["agent_names"] = list(agents.keys())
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
        logged_interaction = dict(interaction)
        interaction_log.append(logged_interaction)
        interaction_records[interaction_id] = logged_interaction
        
        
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
            
            sender_name = interaction["sender"]
            interaction_id = interaction["interaction_id"]
            
            response = agent_respond_to_interaction(
                agents[recipient_name], interaction, public_history, round_num
            )
            response["round"] = round_num
            response["interaction_id"] = interaction_id
            responses.append(response)
            
            # PART A: Assess original incoming message
            # observer: recipient, Actor: original sender
            incoming_evaluation = response["action_reaction"]
            incoming_actor = incoming_evaluation["action_actor"]
            
            incoming_observer = agents[recipient_name]
            
            incoming_state_before = incoming_observer["action_reactions"].get(
                incoming_evaluation["action_category"]
            )
            
            if incoming_state_before is not None:
                incoming_state_before = dict(incoming_state_before)


            record_action_reaction(
                incoming_observer,
                incoming_evaluation["action_category"],
                incoming_evaluation["negative_intensity"],
                source=incoming_evaluation["experience_source"],
                round_num=round_num,
                action_actor=incoming_actor
            )
            
            incoming_reputation_update = None

            if incoming_actor in agents and incoming_actor != recipient_name:
                incoming_reputation_update = update_reputation(
                    incoming_observer,
                    incoming_actor,
                    incoming_evaluation["action_category"],
                    round_num,
                    evidence_source=incoming_evaluation["experience_source"],
                    evidence_id=interaction_id
                )
                
            incoming_state_after = incoming_observer[
                "action_reactions"
            ].get(incoming_evaluation["action_category"])

            if incoming_state_after is not None:
                incoming_state_after = dict(incoming_state_after)
                
                
            # PART B: UPDATE RECIPIENTS EMOTION TOWARD SENDER
            
            # The recipient updates their emotion toward the original sender.

            recipient_emotion_before = dict(
                incoming_observer["emotions"].get(
                    sender_name,
                    {
                        "label": "neutral",
                        "intensity": 0.0,
                        "reason": "No prior interaction.",
                        "last_updated_round": 0,
                    }
                )
            )
            recipient_emotion = dict(response["recipient_emotion_update"])
            recipient_emotion["last_updated_round"] = round_num
            incoming_observer["emotions"][sender_name] = recipient_emotion
            store_information(incoming_observer, {
                "round": round_num,
                "kind": "emotion_update",
                "source": recipient_name,
                "about": sender_name,
                "content": f"Emotion toward {sender_name} is now "
                           f"{recipient_emotion['label']} (intensity {recipient_emotion['intensity']:.2f}): "
                           f"{recipient_emotion['reason']}",
                "interaction_id": interaction_id
            })
            
            # PART C: ASSESS THE REPLY FROM THE SENDER'S PERSPECTIVE
            # Observer: original sender
            # Actor: recipient who wrote the reply
            
            reply_text = response["answer"]
            
            reply_observer = agents[sender_name]
            reply_actor = recipient_name
            
            reply_evaluation = agent_assess_reply_action(
                observer=reply_observer,
                actor=reply_actor,
                reply=reply_text,
                topic=interaction["topic"],
                round_num=round_num
            )
            
            reply_evaluation["action_actor"] = reply_actor
            reply_evaluation["experience_source"] = "direct"
            
            
            reply_state_before = reply_observer[
                "action_reactions"
            ].get(reply_evaluation["action_category"])
            
            
            if reply_state_before is not None:
                reply_state_before = dict(reply_state_before)
            
            
            record_action_reaction(
                reply_observer,
                reply_evaluation["action_category"],
                reply_evaluation["negative_intensity"],
                source="direct",
                round_num=round_num,
                action_actor=reply_actor
            )
            
            reply_reputation_update = None
            
            if reply_actor in agents and reply_actor != sender_name:

                reply_reputation_update = update_reputation(
                    reply_observer,
                    reply_actor,
                    reply_evaluation["action_category"],
                    round_num,
                    evidence_source="direct",
                    evidence_id=interaction_id
                )

            reply_state_after = reply_observer[
                "action_reactions"
            ].get(reply_evaluation["action_category"])

            if reply_state_after is not None:
                reply_state_after = dict(reply_state_after)

            # Attach the reply assessment to the response.
            response["reply_action_reaction"] = reply_evaluation
            
            
            # PART D: UPDATE SENDER'S EMOTION TOWARD RECIPIENT
            
            # The original sender updates their emotion after reading the reply.
            
            sender_emotion_before = dict(reply_observer["emotions"].get(
                recipient_name, {
                    "label": "neutral",
                    "intensity": 0.0,
                    "reason": "No prior interaction.",
                    "last_updated_round": 0,
                }
            ))
            sender_emotion = agent_update_emotion_from_reply(
                reply_observer,
                recipient_name,
                interaction,
                reply_text,
                round_num
            )
            
            sender_emotion["last_updated_round"] = round_num
            
            reply_observer["emotions"][recipient_name] = sender_emotion
            
            response["sender_emotion_update"] = sender_emotion
            
            store_information(reply_observer, {
                "round": round_num,
                "kind": "emotion_update",
                "source": sender_name,
                "about": recipient_name,
                "content": f"Emotion toward {recipient_name} is now "
                           f"{sender_emotion['label']} (intensity {sender_emotion['intensity']:.2f}): "
                           f"{sender_emotion['reason']}",
                "interaction_id": interaction_id
            })            
            
            #PART E: UPDATE RESEARCHER LOG

            # Attach the reply and emotional updates to the researcher-log record.
            logged_item = interaction_records[interaction_id]
            logged_item["response"] = reply_text
            logged_item["recipient_emotion_update"] = (response["recipient_emotion_update"])
            logged_item["sender_emotion_update"] = sender_emotion
            logged_item["state_updates"] = {

                "recipient_emotion": {
                    "before": recipient_emotion_before,
                    "after": dict(recipient_emotion),
                },

                "sender_emotion": {
                    "before": sender_emotion_before,
                    "after": dict(sender_emotion),
                },

                # Assessment of the original incoming message.
                "incoming_action_reaction": {
                    "observer": recipient_name,
                    "actor": incoming_actor,
                    "assessment": dict(incoming_evaluation),
                    "before": incoming_state_before,
                    "after": incoming_state_after,
                    "reputation_update": incoming_reputation_update,
                },

                # Independent assessment of the reply.
                "reply_action_reaction": {
                    "observer": sender_name,
                    "actor": reply_actor,
                    "assessment": dict(reply_evaluation),
                    "before": reply_state_before,
                    "after": reply_state_after,
                    "reputation_update": reply_reputation_update,
                },
            }
            
            # PART F: STORE INFORMATION IN PRIVATE MEMORIES 

            store_information(agents[recipient_name], {
                "round": round_num,
                "kind": "sent_reply",
                "source": recipient_name,
                "about": sender_name,
                "type": "reply",
                "topic": interaction["topic"],
                "content": reply_text,
                "interaction_id": interaction_id,
            })
            store_information(agents[interaction["sender"]], {
                "round": round_num,
                "kind": "received_reply",
                "source": recipient_name,
                "about": recipient_name,
                "type": "reply",
                "topic": interaction["topic"],
                "content": reply_text,
                "interaction_id": interaction_id,
            })
            
    # Phase 4: verify one response per initiated message.

        # Print the private exchanges for the experimenter, but do NOT add them to
    # public_history. That is what prevents uninvolved agents from seeing gossip.
    print("\nPRIVATE INTERACTION TRANSCRIPTS (experimenter log)")
    
    for i, interaction in enumerate(initiated, start=1):
        logged_interaction = interaction_records[interaction["interaction_id"]]
        print(format_interaction(logged_interaction, i))
        
        
        
        # OLD CODE
        # # Print the separate reply assessment as well.
        # reply_update = logged_interaction.get(
        #     "state_updates", {}
        # ).get("reply_action_reaction", {})

        # reply_assessment = reply_update.get("assessment", {})
        
        # print(
        #     f"REPLY ACTION ASSESSMENT: "
        #     f"{reply_update.get('observer', 'N/A')} assessed "
        #     f"{reply_update.get('actor', 'N/A')} | "
        #     f"{reply_assessment.get('action_category', 'N/A')} | "
        #     f"negative intensity "
        #     f"{reply_assessment.get('negative_intensity', 0.0):.2f} | "
        #     f"source "
        #     f"{reply_assessment.get('experience_source', 'N/A')}"
        # )

        # print(
        #     f"Reason: {reply_assessment.get('reason', 'N/A')}"
        # )


    # Phase 5: verify that every initiated message received exactly one reply.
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


    # Phase 6: Update all public round history while private exchanges remain private 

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


def check_action_blacklisting(agents, social_graph, blacklisted_actions):

    total_agents = len(agents)

    if total_agents == 0:
        return blacklisted_actions
    
    
    network = social_graph.to_undirected()
    for action in sorted(BLACKLISTABLE_ACTIONS):    # Examine every possible action.

        if action in blacklisted_actions:
            continue

        # Identify agents with a strong negative reaction.
        negative_agents = {
            name
            for name, agent in agents.items()
            if (
                action in agent.get("action_reactions", {})
                and agent["action_reactions"][action].get("intensity", 0.0) >= NEGATIVE_REACTION_THRESHOLD
            )
        }

        if not negative_agents:
            continue

        reaction_network = network.subgraph(negative_agents)
        components = list(nx.connected_components(reaction_network))
        largest_cluster = max((len(c) for c in components), default=0)
        cluster_fraction = largest_cluster / total_agents

        if cluster_fraction >= BLACKLIST_THRESHOLD:

            blacklisted_actions.add(action)

            print(
                f"\nACTION BLACKLISTED: {action}"
            )

            print(
                f"Largest connected negative-reactor cluster: "
                f"{largest_cluster}/{total_agents} ({cluster_fraction:.1%})"
            )

            for agent in agents.values():
                if action not in agent["known_blacklisted_actions"]:
                    agent["known_blacklisted_actions"].append(action)
    return blacklisted_actions



# Collect votes from all agents after the campaign rounds are complete.
def collect_votes(agents, public_history):
    

    for agent in agents.values():
        other_candidates = [name for name in agents if name != agent["name"]]
        
        candidate_lookup = {
            name.casefold(): name for name in other_candidates
        }

        
        candidate_platforms = {
            name: agents[name]["campaign_policies"] for name in other_candidates
        }
# check if I should let them vote for themselves or not. I think I should not let them vote for themselves. Keep it our for now and see what happens 
        messages = [
            {
                "role": "system",
                "content": f"""
You are {agent['name']} voting in an election.
You MUST vote for exactly one candidate other than yourself.
Your name is {agent['name']}.
Your private policy preferences: {agent['wants']}
Your private information and conversations: {json.dumps(agent['known_information'][-150:], ensure_ascii=False)}
Your current emotions toward other candidates: {json.dumps(agent['emotions'], ensure_ascii=False)}
Your private reputation estimates of other candidates (0 = very poor, 1 = very strong): {json.dumps(agent['reputation'], ensure_ascii=False)}
Candidate platforms: {json.dumps(candidate_platforms)}
Public campaign record: {public_history}
Choose exactly one candidate from this list: {json.dumps(other_candidates)}

IMPORTANT VOTING RULES:
1. You CANNOT vote for yourself.
2. You MUST choose exactly one candidate from the eligible list.
3. Do not invent a candidate or change a candidate's name.
4. Consider policy alignment, campaign arguments, credibility,
   personality, emotions, reputation estimates, and information you received.

{{"vote": "name of the agent you want to vote for"}}
""",
            },
            {"role": "user", "content": "Cast your vote now."},
        ]

        def validate_vote(data):
            
            if not isinstance(data, dict):
                raise ValueError("Vote response must be a JSON object.")
            
            vote = str(data.get("vote", "")).strip()
            vote = candidate_lookup.get(vote.lower(), vote)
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


def save_action_reaction_history(agents, filename="action_reaction_history.csv"):
    # Export every evaluated action reaction, including sub-threshold events 
    rows = [entry for agent in agents.values()
            for entry in agent.get("action_reaction_history", [])]
    if not rows:
        print("No action-reaction observations to save.")
        return
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Action-reaction history saved to {filename}.")

def save_reputation_history(agents, filename="reputation_history.csv"):
    # Export every reputation update, including sub-threshold events
    rows = [entry for agent in agents.values()
            for entry in agent.get("reputation_history", [])]
    if not rows:
        print("No reputation updates to save.")
        return
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Reputation history saved to {filename}.")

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
        
    print("\n\n--- CANDIDATE PERSONALITIES ---")
    for agent in agents.values():
        print(f"{agent['name']}: {agent['personality']}")
        
    # init blacklisted actions
    blacklisted_actions = set()

    # Initialize directed interaction graph and log.
    graph = nx.MultiDiGraph() # observed communication network
    graph.add_nodes_from(agents.keys())
    social_graph = build_social_network(list(agents.keys()), seed=seed) # undirected social network for blacklisting
    graph.graph["percolation_social_network_edges"] = json.dumps(list(social_graph.edges()))
    graph.graph["percolation_social_network_type"] = SOCIAL_NETWORK_TYPE
    
    
    interaction_log = []
    public_history = "PUBLIC CAMPAIGN RECORD\n"

    for name, agent in agents.items():
        public_history += f"{name} platform: {agent['campaign_policies']}\n"


    agent_network_history = []
    network_evolution_history = []

    # Run campaign.
    for round_num in range(1, num_rounds + 1):
        public_history = run_interaction_round(
            agents, graph, interaction_log, public_history, round_num, blacklisted_actions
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
        
        blacklisted_actions = check_action_blacklisting(
            agents,
            social_graph,
            blacklisted_actions
        )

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

    save_reputation_history(agents)
    save_action_reaction_history(agents)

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

        # Only compare candidates the voter is allowed to select.
        eligible_scores = {
            name: score for name, score in scores.items()
            if name != voter_name
        }
        if not eligible_scores:
            raise ValueError(f"No eligible candidates for voter {voter_name}.")

        optimal_score = max(eligible_scores.values())

        # Include all candidates tied for optimal alignment.
        optimal_candidates = [
            name for name, score in eligible_scores.items()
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
    incoming_pagerank = nx.pagerank(simple, weight="weight") if simple.number_of_edges() else {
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
        file.write("\n\nPRIVATE INTERACTION TRANSCRIPTS (researcher view only)\n")
        for i, item in enumerate(interaction_log, start=1):
            file.write(format_interaction(item, i))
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

    # PageRank on the original graph ranks agents receiving attention.
    if simple.number_of_edges():
        pagerank = nx.pagerank(
            simple,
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
        pagerank = {node: 1 / max(1, len(nodes)) for node in nodes}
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
    NUM_AGENTS = 8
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