"""Generate sample training data"""

sample_texts = [
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is transforming the world.",
    "Python is a powerful programming language.",
    "Neural networks can learn complex patterns.",
    "Deep learning models require lots of data.",
    "Natural language processing is fascinating.",
    "Transformers revolutionized NLP tasks.",
    "Artificial intelligence is the future.",
    "Data science combines statistics and programming.",
    "Computer vision can recognize objects in images.",
    "The weather today is sunny and warm.",
    "Coffee is the best drink in the morning.",
    "Reading books expands your knowledge.",
    "Exercise is important for good health.",
    "Music can improve your mood instantly.",
    "Cooking at home saves money.",
    "Travel broadens your perspective on life.",
    "Learning new skills is always rewarding.",
    "Technology continues to evolve rapidly.",
    "Innovation drives progress forward.",
    "Creativity solves complex problems.",
    "Collaboration leads to better outcomes.",
    "Practice makes perfect over time.",
    "Patience is a valuable virtue.",
    "Knowledge is power in modern society.",
]

# Augment with variations
augmented = []
for text in sample_texts:
    augmented.append(text)
    augmented.append(text.lower())
    augmented.append(text.upper())
    # Add slight variations
    words = text.split()
    if len(words) > 3:
        augmented.append(" ".join(words[:-1]) + ".")
        augmented.append(" ".join(words[1:]) + ".")

# Write to file
with open("data.txt", "w") as f:
    for text in augmented:
        f.write(text + "\n")

print(f"Generated {len(augmented)} training samples in data.txt")
