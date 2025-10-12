from langgraph.graph import StateGraph, END
import wandb, random, numpy as np
from collections import defaultdict
import openai
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from jira import create_issue
from typing import List, Dict
from datetime import datetime, timedelta
import os


app = FastAPI()

class FileRequest(BaseModel):
    file: str

class LearnableWeights:
    def __init__(self):
        # Priority weights
        self.critical_weight = 0.5
        self.bug_weight = 0.5
        self.issue_weight = 0.5
        self.high_priority_threshold = 0.6
        
        # Department weights
        self.product_weight = 0.5
        self.engineering_weight = 0.5
        self.marketing_weight = 0.5
        self.design_weight = 0.5
        
        # Learning rate
        self.base_lr = 0.3
        self.lr_decay = 0.95
        self.episode = 0
        
    def get_lr(self):
        return self.base_lr * (self.lr_decay ** self.episode)
    
    def update(self, gradients):
        lr = self.get_lr()
        
        # Update priority weights
        self.critical_weight += lr * gradients.get('critical', 0)
        self.bug_weight += lr * gradients.get('bug', 0)
        self.issue_weight += lr * gradients.get('issue', 0)
        self.high_priority_threshold += lr * gradients.get('threshold', 0) * 0.1
        
        # Update department weights
        self.product_weight += lr * gradients.get('product', 0)
        self.engineering_weight += lr * gradients.get('engineering', 0)
        self.marketing_weight += lr * gradients.get('marketing', 0)
        self.design_weight += lr * gradients.get('design', 0)
        
        # Clip weights
        self.critical_weight = np.clip(self.critical_weight, 0, 2)
        self.bug_weight = np.clip(self.bug_weight, 0, 2)
        self.issue_weight = np.clip(self.issue_weight, 0, 2)
        self.high_priority_threshold = np.clip(self.high_priority_threshold, 0.3, 0.9)
        
        self.product_weight = np.clip(self.product_weight, 0, 2)
        self.engineering_weight = np.clip(self.engineering_weight, 0, 2)
        self.marketing_weight = np.clip(self.marketing_weight, 0, 2)
        self.design_weight = np.clip(self.design_weight, 0, 2)
        
        self.episode += 1

weights = LearnableWeights()

class AgentState(dict): pass

def classify_single_painpoint(text, weights):
    """Classify a single pain point for priority and department"""
    t_lower = text.lower()
    
    # Calculate priority score
    priority_score = 0.0
    if "critical" in t_lower or "urgent" in t_lower or "emergency" in t_lower:
        priority_score += weights.critical_weight
    if "bug" in t_lower or "error" in t_lower or "crash" in t_lower:
        priority_score += weights.bug_weight
    if "issue" in t_lower or "problem" in t_lower:
        priority_score += weights.issue_weight
    
    priority = "high" if priority_score >= weights.high_priority_threshold else "low"
    
    # Calculate department scores
    dept_scores = {
        'product': 0.0,
        'engineering': 0.0,
        'marketing': 0.0,
        'design': 0.0
    }
    
    keywords = {
        'product': ['feature', 'roadmap', 'user story', 'requirement', 'backlog', 'product', 'functionality'],
        'engineering': ['bug', 'code', 'api', 'database', 'technical', 'infrastructure', 'deploy', 'server', 'backend'],
        'marketing': ['campaign', 'growth', 'analytics', 'conversion', 'seo', 'marketing', 'acquisition', 'traffic'],
        'design': ['ui', 'ux', 'interface', 'design', 'wireframe', 'mockup', 'prototype', 'layout', 'visual']
    }
    
    for dept, keys in keywords.items():
        for key in keys:
            if key in t_lower:
                if dept == 'product':
                    dept_scores['product'] += weights.product_weight
                elif dept == 'engineering':
                    dept_scores['engineering'] += weights.engineering_weight
                elif dept == 'marketing':
                    dept_scores['marketing'] += weights.marketing_weight
                elif dept == 'design':
                    dept_scores['design'] += weights.design_weight
    
    # Determine department - force assignment to one of the four departments
    max_dept = max(dept_scores.items(), key=lambda x: x[1])
    
    if max_dept[1] > 0:
        department = max_dept[0]
    else:
        # If no keywords matched, use heuristics to assign department
        if any(word in t_lower for word in ['user', 'customer', 'client', 'experience']):
            department = "product"
        elif any(word in t_lower for word in ['slow', 'performance', 'crash', 'error', 'loading']):
            department = "engineering"
        elif any(word in t_lower for word in ['engagement', 'conversion', 'traffic', 'reach']):
            department = "marketing"
        elif any(word in t_lower for word in ['page', 'button', 'screen', 'look', 'feel']):
            department = "design"
        else:
            # Default fallback: assign to product as catch-all
            department = "product"
    
    return {
        "painpoint": text,
        "priority": priority,
        "department": department,
        "priority_score": priority_score,
        "dept_scores": dept_scores
    }

def routing_node(state):
    """Route all pain points to appropriate departments with priorities"""
    raw_candidates = state.get("candidates", [])
    
    # Extract just the text from candidates
    texts = []
    for c in raw_candidates:
        if isinstance(c, dict) and "text" in c:
            texts.append(c["text"])
        elif isinstance(c, str):
            texts.append(c)
        else:
            texts.append(str(c))
    
    # Classify each pain point
    routed_painpoints = []
    for text in texts:
        classified = classify_single_painpoint(text, weights)
        routed_painpoints.append({
            "painpoint": classified["painpoint"],
            "priority": classified["priority"],
            "department": classified["department"]
        })
    
    # Store detailed info for learning
    state["routed_painpoints"] = routed_painpoints
    state["all_classifications"] = [classify_single_painpoint(text, weights) for text in texts]
    
    return state

# Build simpler graph
graph = StateGraph(dict)
graph.add_node("router", routing_node)
graph.add_edge("router", END)
graph.set_entry_point("router")
graph.set_finish_point("router")
graph = graph.compile()

class LangGraphAgent:
    def __init__(self):
        self.last_state = None
    
    def act(self, candidates):
        result = graph.invoke({"candidates": candidates})
        self.last_state = result
        return result
    
    def learn(self, reward, target_reward=1.0):
        if self.last_state is None:
            return {}
        
        error = target_reward - reward
        all_classifications = self.last_state.get("all_classifications", [])
        
        gradients = {}
        
        # Aggregate features across all pain points
        for classification in all_classifications:
            text = classification["painpoint"].lower()
            priority = classification["priority"]
            department = classification["department"]
            
            # Priority gradients
            has_critical = "critical" in text or "urgent" in text
            has_bug = "bug" in text or "error" in text
            has_issue = "issue" in text or "problem" in text
            
            if error > 0:  # Need to improve
                if priority == "low" and (has_critical or has_bug):
                    gradients['critical'] = gradients.get('critical', 0) + error * (1 if has_critical else 0)
                    gradients['bug'] = gradients.get('bug', 0) + error * (1 if has_bug else 0)
                    gradients['issue'] = gradients.get('issue', 0) + error * (1 if has_issue else 0)
                    gradients['threshold'] = gradients.get('threshold', 0) - error
            
            # Department gradients
            dept_features = classification["dept_scores"]
            for dept in ['product', 'engineering', 'marketing', 'design']:
                if dept_features.get(dept, 0) > 0:
                    gradients[dept] = gradients.get(dept, 0) + error * 0.3
        
        weights.update(gradients)
        return gradients


def extract_pain_points(big_json: dict, n_candidates=15):
    """Extract real pain points from meeting context"""
    transcript = big_json.get("transcript", "")
    queries = big_json.get("generated_queries", [])
    search_results = big_json.get("search_results", [])
    
    # Build a more focused context
    context_parts = []
    if transcript:
        context_parts.append(f"Transcript excerpt: {transcript[:2000]}")
    
    if queries:
        # Handle queries that might be dicts or strings
        query_texts = []
        for q in queries[:10]:
            if isinstance(q, dict):
                query_texts.append(q.get('query', '') or q.get('text', '') or str(q))
            else:
                query_texts.append(str(q))
        if query_texts:
            context_parts.append(f"Queries discussed: {', '.join(query_texts)}")
    
    if search_results:
        results_text = []
        for r in search_results[:5]:
            if isinstance(r, dict):
                title = r.get('title', '') or r.get('text', '') or r.get('content', '')
                if title:
                    results_text.append(title)
            else:
                results_text.append(str(r))
        if results_text:
            context_parts.append(f"Search results: {' | '.join(results_text[:5])}")
    
    context_text = "\n\n".join(context_parts)
    
    prompt = f"""
You are a product manager. Extract CONCRETE, ACTIONABLE pain points from this meeting context.
Focus on technical issues, feature requests, user complaints, bugs, or business problems.

IGNORE vague emotional topics. Focus on SPECIFIC product/technical/business problems.

Examples of GOOD pain points:
- "Mobile app crashes when users upload images larger than 5MB"
- "Dashboard takes 10+ seconds to load for users with large datasets"
- "Email notifications are not being delivered consistently"
- "Users can't export reports to PDF format"
- "Marketing team needs better A/B testing tools"

Examples of BAD pain points (DO NOT include these):
- "Difficulty regulating emotions"
- "Low self-esteem issues"
- "Procrastination problems"

Context:
{context_text[:2500]}

Output ONLY a JSON array of {n_candidates} specific, actionable pain point strings:
["pain point 1", "pain point 2", ...]
"""
    
    try:
        response = openai.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5
        )
        
        text = response.choices[0].message.content
        
        # Try to extract JSON from the response
        start_idx = text.find('[')
        end_idx = text.rfind(']')
        if start_idx != -1 and end_idx != -1:
            json_text = text[start_idx:end_idx+1]
            candidates = json.loads(json_text)
        else:
            candidates = json.loads(text)
        
        # Convert to list of dicts with just text
        if isinstance(candidates, list):
            if len(candidates) > 0 and isinstance(candidates[0], str):
                candidates = [{"text": c} for c in candidates if c.strip()]
            else:
                candidates = [{"text": str(c)} for c in candidates if str(c).strip()]
    except Exception as e:
        print(f"Error extracting pain points: {e}")
        # Fallback: create generic pain points
        candidates = [
            {"text": "Application performance needs optimization"},
            {"text": "User interface requires redesign for better usability"},
            {"text": "API response times are too slow"},
            {"text": "Need better analytics dashboard"},
            {"text": "Mobile app crashes on certain devices"}
        ]
    
    return candidates

def generate_mock_meeting(filename, n=5, difficulty=0.5):
    """Generate mock pain points from a meeting file"""
    with open(filename, "r", encoding="utf-8") as f:
        big_json = json.load(f)
    
    pain_points = extract_pain_points(big_json, n_candidates=n)
    return pain_points[:n]

def compute_reward(result, candidates):
    """Compute reward based on routing quality"""
    routed = result.get("routed_painpoints", [])
    
    if not routed:
        return 0.0
    
    total_reward = 0.0
    count = 0
    
    for item in routed:
        text = item["painpoint"].lower()
        priority = item["priority"]
        department = item["department"]
        
        # Priority reward
        should_be_high = any(word in text for word in ["critical", "urgent", "bug", "error", "crash", "security"])
        if (should_be_high and priority == "high") or (not should_be_high and priority == "low"):
            total_reward += 1.0
        
        # Department reward
        if department in ["product", "engineering", "marketing", "design"]:
            total_reward += 0.5
        
        count += 1
    
    return total_reward / max(count, 1)

def train_langgraph_agent(filename, weights, episodes=40, target_reward=1.0):
    agent = LangGraphAgent()
    rewards_history = []
    success_rate_history = []
    final_result = None
    final_candidates = None

    for ep in range(episodes):
        difficulty = min(ep / episodes, 0.8)
        candidates = generate_mock_meeting(filename=filename, n=random.randint(3, 7), difficulty=difficulty)
        
        result = agent.act(candidates)
        reward = compute_reward(result, candidates)
        
        rewards_history.append(reward)
        window_size = min(10, ep + 1)
        recent_rewards = rewards_history[-window_size:]
        avg_reward = np.mean(recent_rewards)
        success_rate = sum(1 for r in recent_rewards if r >= 0.7) / len(recent_rewards)
        success_rate_history.append(success_rate)
        
        gradients = agent.learn(reward, target_reward)
        
        improvement_rate = (success_rate - success_rate_history[max(0, ep-10)]) / max(ep, 1) if ep > 0 else 0
        
        wandb.log({
            "episode": ep,
            "reward": reward,
            "avg_reward": avg_reward,
            "success_rate": success_rate,
            "improvement_rate": improvement_rate,
            "num_painpoints": len(result.get("routed_painpoints", [])),
            "weights/critical": weights.critical_weight,
            "weights/bug": weights.bug_weight,
            "weights/issue": weights.issue_weight,
            "weights/threshold": weights.high_priority_threshold,
            "weights/product": weights.product_weight,
            "weights/engineering": weights.engineering_weight,
            "weights/marketing": weights.marketing_weight,
            "weights/design": weights.design_weight,
            "learning_rate": weights.get_lr(),
        })

        if ep == episodes - 1:
            final_result = result
            final_candidates = candidates

    # Final output
    print(f"\n{'='*80}")
    print(f"🤖 FINAL AGENT DECISION (after {episodes} episodes)")
    print(f"{'='*80}")
    
    print(f"\n📥 INPUT PAIN POINTS:")
    for i, c in enumerate(final_candidates, 1):
        text = c.get("text", str(c))
        print(f"  {i}. {text}")
    
    print(f"\n🤖 ROUTED PAIN POINTS:")
    for i, pp in enumerate(final_result.get("routed_painpoints", []), 1):
        print(f"  {i}. [{pp['priority'].upper()}] {pp['department'].upper()}: {pp['painpoint']}")
    
    print(f"\n⚙️ CURRENT WEIGHTS:")
    print(f"  Priority Weights:")
    print(f"    Critical: {weights.critical_weight:.3f}")
    print(f"    Bug: {weights.bug_weight:.3f}")
    print(f"    Issue: {weights.issue_weight:.3f}")
    print(f"    Threshold: {weights.high_priority_threshold:.3f}")
    print(f"  Department Weights:")
    print(f"    Product: {weights.product_weight:.3f}")
    print(f"    Engineering: {weights.engineering_weight:.3f}")
    print(f"    Marketing: {weights.marketing_weight:.3f}")
    print(f"    Design: {weights.design_weight:.3f}")
    print(f"  Learning Rate: {weights.get_lr():.4f}")

    print(f"\n✅ Training complete!")
    print(f"Final success rate: {success_rate_history[-1]:.1%}")
    print(f"Final avg reward: {np.mean(rewards_history[-10:]):.2f}")

    return {
        "rewards_history": rewards_history,
        "success_rate_history": success_rate_history,
        "final_result": {
            "routed_painpoints": final_result.get("routed_painpoints", [])
        }
    }

# ============================================================================
# FASTAPI ENDPOINT
# ============================================================================

wandb.init(project="serverless-rl-langgraph", name="pm-agent-v3")

# Initialize OpenAI client
openai.api_key = os.getenv("OPENAI_KEY")

def break_down_painpoint_with_gpt(painpoint: str, priority: str, department: str) -> List[Dict]:
    """
    Use GPT to break down a pain point into multiple actionable tasks.
    Returns a list of task dictionaries with title and description.
    """
    department_map = {
        "engineering": "Engineering",
        "product": "Product",
        "marketing": "Marketing",
        "design": "Design"
    }
    
    team = department_map.get(department.lower(), "Engineering")
    
    prompt = f"""You are a project manager breaking down customer pain points into actionable Jira tasks.

Pain Point: {painpoint}
Priority: {priority}
Department: {team}

Break this pain point down into 1-2 specific, actionable tasks that can be assigned to team members. If you think the priority should not be low it should be medium feel free to change it. And when you break down the pain point into tasks they should still be related to the department Each task should be:
- Concrete and measurable
- Self-contained and achievable
- Ordered logically (investigation → design → implementation → testing/monitoring)
- Appropriate for the {team} team

Return your response as a JSON array with this exact structure:
[
  {{
    "title":PRIORITY:{priority} Brief task title (under 80 characters)",
    "description": "Detailed description of what needs to be done, including acceptance criteria and deliverables (2-3 sentences)"
  }}
]

Only return the JSON array, no additional text."""

    try:
        response = openai.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a expert project manager who breaks down high-level problems into actionable tasks. Always respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1500
        )
        
        tasks_json = response.choices[0].message.content.strip()
        
        # Remove markdown code blocks if present
        if tasks_json.startswith("```json"):
            tasks_json = tasks_json.replace("```json", "").replace("```", "").strip()
        elif tasks_json.startswith("```"):
            tasks_json = tasks_json.replace("```", "").strip()
        
        tasks = json.loads(tasks_json)
        
        # Add team and priority to each task
        for task in tasks:
            task["team"] = team
            task["priority"] = priority
        
        return tasks
        
    except Exception as e:
        print(f"⚠️ GPT breakdown failed for '{painpoint}': {str(e)}")
        # Fallback to a simple breakdown
        return [{
            "title": f"Address: {painpoint}",
            "description": f"Investigate and resolve the following issue: {painpoint}. Document findings and implement a solution.",
            "team": team,
            "priority": priority
        }]

def calculate_due_date(priority: str, task_index: int) -> str:
    """Calculate due date based on priority and task sequence."""
    base_days = {
        "high": 7,
        "medium": 14,
        "low": 30
    }
    
    days_ahead = base_days.get(priority.lower(), 14) + (task_index * 3)
    due_date = datetime.now() + timedelta(days=days_ahead)
    return due_date.strftime("%Y-%m-%d")

def process_painpoints_to_jira(routed_painpoints: List[Dict]) -> List[Dict]:
    """
    Process routed pain points and create Jira issues for each broken-down task.
    Uses GPT to intelligently break down each pain point.
    
    Args:
        routed_painpoints: List of pain point dictionaries with painpoint, priority, and department
        
    Returns:
        List of created Jira issue responses
    """
    created_issues = []
    
    for painpoint_data in routed_painpoints:
        painpoint = painpoint_data.get("painpoint", "")
        priority = painpoint_data.get("priority", "medium")
        department = painpoint_data.get("department", "engineering")
        
        print(f"🤖 Using GPT to break down: {painpoint}")
        
        # Use GPT to break down the pain point into actionable tasks
        tasks = break_down_painpoint_with_gpt(painpoint, priority, department)
        
        print(f"   → Generated {len(tasks)} tasks")
        
        # Create Jira issue for each task
        for idx, task in enumerate(tasks):
            due_date = calculate_due_date(priority, idx)
            
            try:
                issue_response = create_issue(
                    title=task["title"],
                    description=task["description"],
                    due_date=due_date,
                    team=task["team"]
                )
                
                created_issues.append({
                    "painpoint": painpoint,
                    "task_title": task["title"],
                    "jira_response": issue_response,
                    "status": "created",
                    "due_date": due_date
                })
                
                print(f"   ✅ Created: {task['title']}")
                
            except Exception as e:
                created_issues.append({
                    "painpoint": painpoint,
                    "task_title": task["title"],
                    "error": str(e),
                    "status": "failed"
                })
                print(f"   ❌ Failed: {task['title']} - Error: {str(e)}")
    
    return created_issues

# FastAPI endpoint integration
@app.post("/receive-filename")
async def receive_filename(request: FileRequest):
    filename = request.file
    filename = "/Users/savirdillikar/aws-hack/weave_hacks/" + request.file
    if not filename:
        raise HTTPException(status_code=400, detail="Filename cannot be empty")
    
    print(f"📥 Received filename: {filename}")
    metrics = train_langgraph_agent(filename, weights, episodes=3, target_reward=1.0)
    print(f"✅ Training completed for file: {filename}")
    
    # Extract routed pain points
    routed_painpoints = metrics["final_result"]["routed_painpoints"]
    
    # Convert pain points to Jira issues using GPT
    print(f"🎯 Processing {len(routed_painpoints)} pain points with GPT...")
    created_issues = process_painpoints_to_jira(routed_painpoints)
    
    # Count successes and failures
    successful = sum(1 for issue in created_issues if issue["status"] == "created")
    failed = sum(1 for issue in created_issues if issue["status"] == "failed")
    
    print(f"✅ Successfully created {successful} Jira issues")
    if failed > 0:
        print(f"❌ Failed to create {failed} Jira issues")
    
    return {
        "status": "ok",
        "routed_painpoints": routed_painpoints,
        "jira_issues_created": successful,
        "jira_issues_failed": failed,
        "details": created_issues,
        "message": f"Pain points routed and {successful} Jira issues created successfully"
    }