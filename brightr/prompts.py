"""Every prompt the system sends. Frozen after the pilot (see results/pilot.json)."""

# What each corpus contains, in the spirit of the official per-task instructions in BRIGHT's configs/.
CORPUS = {
    "biology": "passages from web pages (Wikipedia articles, textbooks, papers, blogs) that answers on Biology StackExchange cite",
    "earth_science": "passages from web pages (Wikipedia articles, papers, agency sites, blogs) that answers on Earth Science StackExchange cite",
    "economics": "passages from web pages (Wikipedia articles, papers, reports, blogs) that answers on Economics StackExchange cite",
    "psychology": "passages from web pages (Wikipedia articles, papers, textbooks, blogs) that answers on Psychology StackExchange cite",
    "robotics": "passages from web pages (ROS documentation and wiki pages, GitHub READMEs and source, tutorials, papers) that answers on Robotics StackExchange cite",
    "stackoverflow": "passages from web pages (official library and language documentation, references, tutorials) that answers on Stack Overflow cite",
    "sustainable_living": "passages from web pages (Wikipedia articles, government and NGO pages, papers, blogs) that answers on Sustainable Living StackExchange cite",
    "leetcode": "other LeetCode-style programming problems, each with its full statement and a Python solution; the relevant ones are solved with the same algorithm or data-structure technique as the query",
    "pony": "paragraphs of the Pony programming language documentation (tutorial, syntax, standard library); the relevant ones describe the syntax and library features needed to write the requested Pony code",
    "aops": "math competition problems with worked solutions; the relevant ones are solved with the same theorem or problem-solving technique as the query",
    "theoremqa_questions": "STEM problems with worked solutions; the relevant ones are solved with the same theorem or formula as the query",
    "theoremqa_theorems": "statements of theorems, definitions and lemmas (ProofWiki style); the relevant ones are the theorems needed to solve the query",
}

REASON_SYSTEM = (
    "You help a keyword search engine (BM25) find documents for hard questions where the answer does not share "
    "words with the question. For each query you write a search text that reads like the document that would "
    "answer it. Be concrete and use the exact technical vocabulary such a document would contain."
)

REASON_PROMPT = """The corpus for these queries contains {corpus}.

For each query below:
1. Identify the essential problem: the concept, mechanism, theorem, algorithm, API or fact it really hinges on.
2. Write a search text of 250-400 words that reads like the passage that would answer it. Name the key concepts \
explicitly (scientific terms, theorem or law names, algorithm and data-structure names, function/class/keyword \
names), include likely synonyms, and sketch the answer. Do not restate the question.

{queries}

Return one item per query with its id."""

REASON_SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "search_text": {"type": "string"}},
        "required": ["id", "search_text"]}}},
    "required": ["items"],
}

RERANK_SYSTEM = (
    "You are an expert judge of retrieval relevance for reasoning-intensive questions. A passage is relevant "
    "when an expert answering the query would cite it, because it supplies the concept, theorem, technique, "
    "syntax or fact the answer depends on, even if it shares few words with the query. Keyword overlap alone "
    "is not relevance."
)

RERANK_PROMPT = """The corpus contains {corpus}.

QUERY:
{query}
{hint}
CANDIDATE PASSAGES (truncated):
{passages}

Grade every candidate that is at least somewhat relevant:
3 = supplies the key knowledge the answer depends on (an expert would cite it)
2 = clearly helpful for answering, but not the key piece
1 = same topic, little help
Leave out candidates that are irrelevant (grade 0). Use the candidate numbers in brackets."""

RERANK_SCHEMA = {
    "type": "object",
    "properties": {"graded": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "grade": {"type": "integer", "enum": [1, 2, 3]}},
        "required": ["n", "grade"]}}},
    "required": ["graded"],
}
