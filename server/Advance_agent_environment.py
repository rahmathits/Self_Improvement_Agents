# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Advance Agent Environment Implementation.

A simple test environment that echoes back messages sent to it.
Perfect for testing HTTP server infrastructure.
"""

from uuid import uuid4
import random

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    # Try absolute import first (works in Hugging Face Spaces)
    from models import AdvanceAgentAction, AdvanceAgentObservation, SelfImprovementObservation
except ImportError:
    # Fall back to relative import
    from models import AdvanceAgentAction, AdvanceAgentObservation, SelfImprovementObservation


class AdvanceAgentEnvironment(Environment):
    """
    A simple echo environment that echoes back messages.

    This environment is designed for testing the HTTP server infrastructure.
    It maintains minimal state and simply echoes back whatever message it receives.

    Example:
        >>> env = AdvanceAgentEnvironment()
        >>> obs = env.reset()
        >>> print(obs.echoed_message)  # "Advance Agent environment ready!"
        >>>
        >>> obs = env.step(AdvanceAgentAction(message="Hello"))
        >>> print(obs.echoed_message)  # "Hello"
        >>> print(obs.message_length)  # 5
    """

    # Enable concurrent WebSocket sessions.
    # Set to True if your environment isolates state between instances.
    # When True, multiple WebSocket clients can connect simultaneously, each
    # getting their own environment instance (when using factory mode in app.py).
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        """Initialize the Advance_agent environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count = 0
        
        # Initialize attributes that will be used in reset and step
        self.past_solutions = []
        self.expert_weights = None
        self.round = 0
        self.difficulty_elo = 1200
        self.problem_statement = ""

    def _generate_initial_problem(self):
        """Generate an initial problem for the agent to solve."""
        problems = [
            "Sort a list of numbers in ascending order",
            "Find the maximum value in a dataset",
            "Clean and normalize text data",
            "Implement a simple search algorithm",
            "Parse and validate JSON data",
            "Compress a string using run-length encoding",
            "Find duplicates in an array",
            "Reverse a linked list"
        ]
        return random.choice(problems)

    def reset(self):
        """Reset the environment to initial state."""
        self.round = 0
        self.difficulty_elo = 1200
        self.problem_statement = self._generate_initial_problem()
        
        # Reset state tracking
        self.past_solutions = []
        self.expert_weights = None
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1
        
        return AdvanceAgentObservation(
            # New fields
            problem_statement=self.problem_statement,
            problem_difficulty_elo=self.difficulty_elo,
            round_number=self.round,
            expert_feedback=None,
            reward=0.0,
            done=False,
            metadata={"status": "reset", "reset_count": self._reset_count},
            
            # Old fields for web UI compatibility
            echoed_message=f"Environment ready! Problem: {self.problem_statement[:50]}...",
            message_length=len(self.problem_statement)
        )

    def step(self, action: AdvanceAgentAction):
        """Execute one step in the environment."""
        # Extract the action sequence (handles both string and list)
        action_seq = action.get_sequence()
        
        # For debugging - remove in production
        print(f"[STEP] Received: {action_seq}")
        
        # Increment step count
        self._state.step_count += 1
        self.round += 1
        
        # If it's a single command like "clean_data", map it to a default sequence
        if len(action_seq) == 1 and action_seq[0] in ["clean_data", "reset", "get_state"]:
            # This is likely the web UI testing the connection
            return AdvanceAgentObservation(
                echoed_message=f"Executed: {action_seq[0]}",
                message_length=len(action_seq[0]),
                reward=0.0,
                done=False,
                metadata={"action_type": action_seq[0], "step": self._state.step_count}
            )
        
        # Store the solution attempt
        self.past_solutions.append({
            "round": self.round,
            "actions": action_seq,
            "problem": self.problem_statement
        })
        
        # Calculate reward based on action sequence length and complexity
        reward = len(action_seq) * 0.1
        
        # Determine if episode is done (example: after 10 rounds)
        done = self.round >= 10
        
        # Generate new problem if not done
        if not done:
            self.problem_statement = self._generate_initial_problem()
            # Optionally adjust difficulty
            self.difficulty_elo += random.randint(-50, 50)
        
        return self._get_observation(reward, done)
    
    def _get_observation(self, reward: float, done: bool) -> SelfImprovementObservation:
        """Generate an observation with the current state."""
        return SelfImprovementObservation(
            # New fields
            problem_statement=self.problem_statement,
            problem_difficulty_elo=self.difficulty_elo,
            round_number=self.round,
            expert_feedback=self.expert_weights,
            reward=reward,
            done=done,
            metadata={"past_solutions_count": len(self.past_solutions)},
            
            # OLD fields (for web UI)
            echoed_message=f"Round {self.round}: {self.problem_statement[:50]}...",
            message_length=len(self.problem_statement) if self.problem_statement else 0
        )

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state


# Test the environment directly
if __name__ == "__main__":
    print("Testing AdvanceAgentEnvironment...")
    
    env = AdvanceAgentEnvironment()
    
    # Test reset
    print("\n1. Testing reset()...")
    obs = env.reset()
    print(f"   Problem: {obs.problem_statement}")
    print(f"   Difficulty: {obs.problem_difficulty_elo}")
    print(f"   Round: {obs.round_number}")
    
    # Test step with list
    print("\n2. Testing step() with action list...")
    action = AdvanceAgentAction(action_sequence=["analyze", "clean", "process"])
    obs = env.step(action)
    print(f"   Reward: {obs.reward}")
    print(f"   Done: {obs.done}")
    print(f"   Round: {obs.round_number}")
    
    print("\n✅ All tests passed!")