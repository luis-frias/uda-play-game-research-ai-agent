"""Document loaders for UdaPlay. JSON games loader only."""
import json
import os
from pathlib import Path
from typing import Union, Optional

from lib.documents import Corpus, Document
from lib.schemas import Game, adapt_starter_game_to_game


def _game_to_searchable_text(game: Game) -> str:
    parts = [
        game.title,
        game.developer or "",
        game.publisher or "",
        game.release_date or "",
        ", ".join(game.platforms) if game.platforms else "",
        game.description or "",
        game.genre or "",
    ]
    return " | ".join(p for p in parts if p)


def _game_to_metadata(game: Game, source: str = "internal") -> dict:
    return {
        "title": game.title,
        "developer": game.developer or "",
        "publisher": game.publisher or "",
        "release_date": game.release_date or "",
        "platforms": ",".join(game.platforms) if game.platforms else "",
        "genre": game.genre or "",
        "source": source,
    }


class JSONGamesLoader:
    """
    Load games from JSON files into a Corpus of Documents for vector storage.
    Supports both:
    1. Single JSON file with array of games (legacy format)
    2. Directory of individual JSON files (starter project format)
    Each game becomes one Document with searchable content and metadata.
    """

    def __init__(self, json_path: Union[str, Path], use_starter_format: bool = False):
        """
        Initialize the loader.
        
        Args:
            json_path: Path to JSON file or directory containing JSON files
            use_starter_format: If True, expects starter format (Name, Platform, YearOfRelease)
                              and loads from directory. If False, loads from single JSON file.
        """
        self.json_path = Path(json_path)
        self.use_starter_format = use_starter_format

    def load(self) -> Corpus:
        """Load games from JSON file(s) and return a Corpus."""
        if self.use_starter_format:
            return self._load_from_directory()
        else:
            return self._load_from_single_file()

    def _load_from_single_file(self) -> Corpus:
        """Load games from a single JSON file (legacy format)."""
        if not self.json_path.exists():
            return Corpus()
        with open(self.json_path, encoding="utf-8") as f:
            data = json.load(f)
        games = data if isinstance(data, list) else data.get("games", data.get("data", []))
        corpus = Corpus()
        for i, g in enumerate(games):
            game = Game.model_validate(g) if isinstance(g, dict) else g
            doc_id = f"game-{i}-{game.title.replace(' ', '_')[:50]}"
            content = _game_to_searchable_text(game)
            metadata = _game_to_metadata(game)
            corpus.append(
                Document(id=doc_id, content=content, metadata=metadata)
            )
        return corpus

    def _load_from_directory(self) -> Corpus:
        """Load games from a directory of individual JSON files (starter format)."""
        if not self.json_path.exists() or not self.json_path.is_dir():
            return Corpus()
        
        corpus = Corpus()
        json_files = sorted([f for f in self.json_path.iterdir() if f.suffix == ".json"])
        
        for json_file in json_files:
            try:
                with open(json_file, encoding="utf-8") as f:
                    starter_data = json.load(f)
                
                # Adapt starter format to Game schema
                game = adapt_starter_game_to_game(starter_data)
                
                # Use filename (without extension) as ID, e.g., "001" from "001.json"
                doc_id = json_file.stem
                content = _game_to_searchable_text(game)
                metadata = _game_to_metadata(game)
                
                corpus.append(
                    Document(id=doc_id, content=content, metadata=metadata)
                )
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                # Skip invalid files but continue processing others
                print(f"Warning: Skipping {json_file.name} due to error: {e}")
                continue
        
        return corpus
