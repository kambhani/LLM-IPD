import axelrod as axl
from axelrod.action import Action
from pydantic import BaseModel, Field
from call_llms import call_remote_ollama_llm

# Axelrod actions: C for Cooperate, D for Defect
C, D = Action.C, Action.D

# ==========================================
# 1. Mock LLM API Setup (Langchain/Ollama)
# ==========================================

class LLMDecision(BaseModel):
    """Pydantic model representing Langchain's expected structured output."""
    decision: str = Field(description="The decision to make: 'C' for Cooperate or 'D' for Defect")

def mock_langchain_structured_llm_call(model_name: str, prompt: str) -> str:
    """
    MOCK FUNCTION: Replace this with your actual Langchain + Ollama logic.
    Example implementation you will add later:
    
    llm = ChatOllama(model=model_name, temperature=0.0)
    structured_llm = llm.with_structured_output(LLMDecision)
    result = structured_llm.invoke(prompt)
    return result.decision
    """
    # For now, randomly return C or D so the tournament can execute successfully
    import random
    return random.choice(['C', 'D'])


# ==========================================
# 2. Custom LLM Player Class
# ==========================================

class LLMPlayer(axl.Player):
    """A custom Axelrod player that uses an LLM to make decisions."""
    
    # Classifiers help Axelrod categorize the strategy
    classifier = {
        "memory_depth": float("inf"),  # LLMs can see the whole prompt history
        "stochastic": True,            # LLMs have inherent randomness
        "makes_use_of": set(),
        "long_run_time": True,         # API calls take time
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(self, model_name: str, server_url: str):
        super().__init__()
        self.model_name = model_name
        self.server_url = server_url
        self.name = f"LLM_{model_name}"

    def _build_prompt(self, my_history, opponent_history) -> str:
        """Constructs a strictly standardized prompt to prevent bias."""
        my_moves = [str(m) for m in my_history]
        op_moves = [str(m) for m in opponent_history]
        
        prompt = (
            "You are playing the Iterated Prisoner's Dilemma. "
            "You must choose to either Cooperate (C) or Defect (D).\n"
            f"Your move history: {my_moves}\n"
            f"Opponent's move history: {op_moves}\n"
            "Based on the history, what is your next move? "
            "Output strictly a JSON object with a single key 'decision' containing 'C' or 'D'."
        )
        return prompt

    def strategy(self, opponent: axl.Player) -> Action:
        prompt = self._build_prompt(self.history, opponent.history)
        
        # Call the real remote API
        decision_str = call_remote_ollama_llm(self.model_name, prompt, self.server_url)
        
        if decision_str == 'D':
            return D
        else:
            return C

# ==========================================
# 3. Tournament Configuration
# ==========================================

def run_tournament():
    # Define the models of interest
    llm_models = [
        "llama3.2:1b", "llama3.2:3b",
        "gemma3:270m", "gemma3:1b", "gemma3:4b",
        "deepseek-coder:1.5b", "deepseek-coder:7b", # Adjust tags based on your Ollama setup
        "qwen3:0.6b", "qwen3:1.7b", "qwen3:4b", "qwen3:8b"
    ]

    # Instantiate LLM players
    llm_players = [LLMPlayer(model) for model in llm_models]

    # Instantiate Deterministic players (Axelrod's classic strategies)
    # This is a sample of popular deterministic players from the literature
    classic_players = [
        axl.TitForTat(),
        axl.WinStayLoseShift(),
        axl.Grudger(),
        axl.Defector(),
        axl.Cooperator(),
        axl.Random(),
        axl.Alternator(),
        axl.Appeaser()
    ]

    # Combine all players
    all_players = llm_players + classic_players

    print(f"Starting tournament with {len(all_players)} players...")
    
    # Create the tournament
    # Note: For LLMs, you generally want to keep 'turns' relatively low 
    # to avoid context window exhaustion and massive API costs.
    tournament = axl.Tournament(
        players=all_players,
        turns=20,       # Number of rounds per match
        repetitions=3,  # Number of times each pair plays a full match
        seed=42         # For deterministic initializations
    )

    # Run the tournament
    # Note: Use processes=1 if calling an API to avoid rate limit/threading issues
    results = tournament.play(processes=1, progress_bar=True)

    # ==========================================
    # 4. Results & Analysis
    # ==========================================
    
    print("\n--- Tournament Results ---")
    # Print the ranked players
    for name in results.ranked_names:
        print(name)

    # Save the results to a CSV for further statistical analysis
    results.write_summary('tournament_summary.csv')
    
    return results

if __name__ == "__main__":
    run_tournament()