# UdaPlay - AI Game Research Agent Project

UdaPlay is an AI-powered research agent for the video game industry. The project is delivered in two Jupyter notebooks: Part 1 builds a vector database (RAG) from game data; Part 2 implements an agent with retrieve, evaluate, and web-search tools.

## Getting Started

Instructions for how to get a copy of the project running on your local machine.

### Dependencies

- Python 3.11+
- chromadb
- openai
- tavily-python
- python-dotenv
- pydantic

Create a `.env` file in the project root with:
```
OPENAI_API_KEY="YOUR_KEY"
CHROMA_OPENAI_API_KEY="YOUR_KEY"
TAVILY_API_KEY="YOUR_KEY"
```

### Installation

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install chromadb openai tavily-python python-dotenv pydantic
   ```

3. Ensure `.env` is in the project root (`uda-play-agent/`) with the API keys above.

4. Open the project folder `uda-play-agent` as the working directory, then run the notebooks in order: `Udaplay_01_starter_project.ipynb` then `Udaplay_02_starter_project.ipynb`.

## Testing

Run all cells in each notebook from the project root. Part 1 loads 15 games into ChromaDB and runs a semantic search. Part 2 runs the agent and optional state-machine workflow; use the sample questions in the notebook to verify answers and sources.

### Break Down Tests

- **Part 1:** Running all cells loads the `games/` data into the vector store and prints the document count; the final cell runs a semantic search (e.g. "racing game") and shows results. Success: 15 documents loaded and search returns results.
- **Part 2:** Running all cells initializes the agent and optional state machine. The test cells ask sample questions (e.g. release dates, platforms). Success: the agent returns answers with cited sources and no errors.

## Project Instructions

This section should contain all the student deliverables for the project.

- Complete **Part 1** in `Udaplay_01_starter_project.ipynb`: set up ChromaDB, load game data from `games/`, and run semantic search.
- Complete **Part 2** in `Udaplay_02_starter_project.ipynb`: implement the three tools (`retrieve_game`, `evaluate_retrieval`, `game_web_search`), wire the agent, and test with the provided questions. Optionally implement long-term memory and the explicit state machine in the Advanced section.

## Built With

* [ChromaDB](https://www.trychroma.com/) - Vector database for embeddings and retrieval
* [OpenAI API](https://platform.openai.com/) - Embeddings and LLM (GPT-4o-mini)
* [Tavily](https://tavily.com/) - Web search API
* [Python](https://www.python.org/) - 3.11+
* [Pydantic](https://docs.pydantic.dev/) - Data validation and settings

## License

See repository for license information.
