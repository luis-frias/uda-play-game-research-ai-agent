# UdaPlay - AI Game Research Agent Project

UdaPlay is an AI-powered research agent for the video game industry. The project is delivered in two Jupyter notebooks: Part 1 builds a vector database (RAG) from game data; Part 2 implements an agent with retrieve, evaluate, and web-search tools, multi-turn conversation, cited answers, and visible tool usage.

## Getting Started

Instructions for how to get a copy of the project running on your local machine.

### Dependencies

- Python 3.11+
- chromadb
- openai
- tavily-python
- python-dotenv
- pydantic
- ipykernel (for Jupyter notebook kernel)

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
   pip install chromadb openai tavily-python python-dotenv pydantic ipykernel
   ```

3. Register the project venv as a Jupyter kernel so notebooks use it:
   ```bash
   python -m ipykernel install --user --name=udaplay --display-name="Python (udaplay)"
   ```

4. Ensure `.env` is in the project root (`uda-play-game-research-ai-agent/`) with the API keys above.

5. Open the project folder `uda-play-game-research-ai-agent` as the working directory. In Jupyter/VS Code, select the kernel **Python (udaplay)** for each notebook, then run them in order: `Udaplay_01_starter_project.ipynb` then `Udaplay_02_starter_project.ipynb`.

6. Validate the venv setup (with venv activated):
   ```bash
   which python
   echo $VIRTUAL_ENV
   pip show chromadb openai tavily-python python-dotenv pydantic ipykernel
   python -c "from chromadb.utils import embedding_functions; print('OK')"
   jupyter kernelspec list
   ```
   Success: `python` points to `venv/bin/python`, `VIRTUAL_ENV` is set, all packages show version info, the chromadb import prints `OK`, and `udaplay` appears in the kernel list.

## Testing

Run all cells in each notebook from the project root. Part 1 loads 15 games into ChromaDB and runs a semantic search. Part 2 runs the agent with sample questions, a multi-turn conversation demo, and optional state-machine workflow; outputs show tool calls, reasoning, cited sources, and answers.

### Break Down Tests

- **Part 1:** Running all cells loads the `games/` data into the vector store and prints the document count; the final cell runs a semantic search (e.g. "racing game") and shows results. Success: 15 documents loaded and search returns results.
- **Part 2:** Running all cells initializes the agent and optional state machine. The test cells ask sample questions (e.g. release dates, platforms) and run a multi-turn conversation demo. Success: the agent returns answers with cited sources, displays tool calls and results, demonstrates multi-turn context retention, and no errors.

## Project Instructions

This section should contain all the student deliverables for the project.

- Complete **Part 1** in `Udaplay_01_starter_project.ipynb`: set up ChromaDB, load game data from `games/`, and run semantic search.
- Complete **Part 2** in `Udaplay_02_starter_project.ipynb`: implement the three tools (`retrieve_game`, `evaluate_retrieval`, `game_web_search`), wire the agent, add a multi-turn conversation demo, ensure answers include a Sources section and display tool usage, then test with the provided questions. Optionally implement long-term memory and the explicit state machine in the Advanced section.

## Built With

* [ChromaDB](https://www.trychroma.com/) - Vector database for embeddings and retrieval
* [OpenAI API](https://platform.openai.com/) - Embeddings and LLM (GPT-4o-mini)
* [Tavily](https://tavily.com/) - Web search API
* [Python](https://www.python.org/) - 3.11+
* [Pydantic](https://docs.pydantic.dev/) - Data validation and settings

## License

See repository for license information.
