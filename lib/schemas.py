"""Pydantic models for games and UdaPlay reports."""
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class Game(BaseModel):
    """Schema for a game entry in data/games.json."""
    title: str
    developer: Optional[str] = None
    publisher: Optional[str] = None
    release_date: Optional[str] = None
    platforms: List[str] = Field(default_factory=list)
    description: Optional[str] = None
    genre: Optional[str] = None


def adapt_starter_game_to_game(starter_data: Dict[str, Any]) -> Game:
    """
    Convert starter project game format to Game schema.
    
    Starter format: Name, Platform (string), Genre, Publisher, Description, YearOfRelease
    Game format: title, platforms (list), genre, publisher, description, release_date
    
    Args:
        starter_data: Dictionary with starter format fields
        
    Returns:
        Game object with adapted fields
    """
    return Game(
        title=starter_data.get("Name", ""),
        developer=None,  # Starter format doesn't have developer
        publisher=starter_data.get("Publisher", ""),
        release_date=str(starter_data.get("YearOfRelease", "")) if starter_data.get("YearOfRelease") else None,
        platforms=[starter_data.get("Platform", "")] if starter_data.get("Platform") else [],
        description=starter_data.get("Description", ""),
        genre=starter_data.get("Genre", ""),
    )


class RetrievalEvaluation(BaseModel):
    """Structured output from evaluate_retrieval step."""
    sufficient: bool = Field(description="Whether the retrieved context answers the question")
    confidence: str = Field(description="One of: high, medium, low")
    reason: Optional[str] = Field(default=None, description="Brief reason for the decision")


class ReportSource(BaseModel):
    """A cited source in the final report."""
    title: Optional[str] = None
    url: Optional[str] = None


class UdaPlayReport(BaseModel):
    """Structured final report."""
    answer: str = Field(default="", description="The main answer text")
    sources: List[ReportSource] = Field(default_factory=list, description="Cited sources")
    confidence: str = Field(default="medium", description="Confidence level: high, medium, low")
    games_mentioned: List[str] = Field(default_factory=list, description="Game titles mentioned")
