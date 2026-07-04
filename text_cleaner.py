import re


FILLERS = {"um", "uh", "hmm", "erm"}


def remove_fillers(text):
    words = text.split()
    words = [w for w in words if w.lower() not in FILLERS]
    return " ".join(words)


def remove_repeated_words(text):
    words = text.split()
    cleaned = []

    prev = None
    for w in words:
        if w.lower() != prev:
            cleaned.append(w)
        prev = w.lower()

    return " ".join(cleaned)


def remove_partial_repetition(text):
    # th-th-this → this
    text = re.sub(r"\b(\w+)-\1-(\w+)", r"\2", text)
    return text


def clean_text(text):
    text = remove_partial_repetition(text)
    text = remove_fillers(text)
    text = remove_repeated_words(text)
    return text


if __name__ == "__main__":
    sample = input("Enter text: ")
    print("\nCleaned text:")
    print(clean_text(sample))
