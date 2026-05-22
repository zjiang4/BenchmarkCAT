"""
Answer Extraction Module for BenchmarkCAT

Implements multi-strategy answer extraction from LLM responses
with confidence scoring and fuzzy matching capabilities.
"""

import re
import json
import logging
from enum import Enum
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass, field
import unicodedata

logger = logging.getLogger(__name__)


class ExtractionStrategy(str, Enum):
    """Available answer extraction strategies."""
    JSON_EXACT = "json_exact"
    JSON_FUZZY = "json_fuzzy"
    REGEX_PATTERNS = "regex_patterns"
    LETTER_EXTRACTION = "letter_extraction"
    SEMANTIC_MATCHING = "semantic_matching"
    MULTI_STAGE = "multi_stage"


@dataclass
class ExtractedAnswer:
    """Result of answer extraction."""
    answer: Optional[str]
    confidence: float
    strategy: str
    raw_response: str
    match_details: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_valid(self) -> bool:
        """Check if extraction was successful."""
        return self.answer is not None and self.answer in ['A', 'B', 'C', 'D', 'E']


@dataclass
class MatchResult:
    """Result of answer matching."""
    is_correct: bool
    confidence: float
    match_type: str
    extracted: str
    correct: str
    details: Dict[str, Any] = field(default_factory=dict)


class AnswerExtractor:
    """
    Multi-strategy answer extractor for LLM responses.
    
    Strategies are tried in order of reliability:
    1. JSON exact parsing
    2. JSON fuzzy parsing (handles malformed JSON)
    3. Regex pattern matching
    4. Standalone letter extraction
    5. Semantic matching (if enabled)
    """
    
    DEFAULT_PATTERNS = [
        r'[\{\s]*"Answer"[\s]*:\s*"?([A-E])"?',
        r'[\{\s]*"answer"[\s]*:\s*"?([A-E])"?',
        r'[\{\s]*"Answer"[\s]*:\s*"([A-E])"',
        r'[\{\s]*"answer"[\s]*:\s*"([A-E])"',
        r'"Answer"\s*:\s*"?([A-E])"?',
        r'"answer"\s*:\s*"?([A-E])"?',
        r"'Answer'\s*:\s*'?([A-E])'?",
        r"'answer'\s*:\s*'?([A-E])'?",
        r'Answer:\s*([A-E])',
        r'answer:\s*([A-E])',
        r'ANSWER:\s*([A-E])',
        r'The answer is\s*([A-E])',
        r'The correct answer is\s*([A-E])',
        r'Correct answer:\s*([A-E])',
        r'I choose\s*([A-E])',
        r'I select\s*([A-E])',
        r'My answer is\s*([A-E])',
        r'答案是\s*([A-E])',
        r'选择\s*([A-E])',
        r'选\s*([A-E])',
    ]
    
    def __init__(
        self,
        strategies: Optional[List[ExtractionStrategy]] = None,
        confidence_threshold: float = 0.7,
        custom_patterns: Optional[List[str]] = None,
        valid_options: List[str] = None
    ):
        """
        Initialize the answer extractor.
        
        Args:
            strategies: List of strategies to use (default: all in order)
            confidence_threshold: Minimum confidence to accept extraction
            custom_patterns: Additional regex patterns to try
            valid_options: Valid answer options (default: A-E)
        """
        self.strategies = strategies or list(ExtractionStrategy)
        self.confidence_threshold = confidence_threshold
        self.valid_options = valid_options or ['A', 'B', 'C', 'D', 'E']
        
        self.patterns = self.DEFAULT_PATTERNS.copy()
        if custom_patterns:
            self.patterns.extend(custom_patterns)
    
    def extract(self, response: str) -> ExtractedAnswer:
        """
        Extract answer from LLM response using multiple strategies.
        
        Args:
            response: Raw LLM response text
            
        Returns:
            ExtractedAnswer with extraction results
        """
        if not response:
            return ExtractedAnswer(
                answer=None,
                confidence=0.0,
                strategy="none",
                raw_response=response,
                match_details={"error": "Empty response"}
            )
        
        response = self._preprocess(response)
        
        for strategy in self.strategies:
            result = self._try_strategy(strategy, response)
            if result and result.confidence >= self.confidence_threshold:
                return result
        
        return ExtractedAnswer(
            answer=None,
            confidence=0.0,
            strategy="failed",
            raw_response=response,
            match_details={"error": "No valid answer found"}
        )
    
    def _preprocess(self, response: str) -> str:
        """Preprocess response for better extraction."""
        response = response.strip()
        response = unicodedata.normalize('NFKC', response)
        response = response.replace('\u201c', '"').replace('\u201d', '"')
        response = response.replace('\u2018', "'").replace('\u2019', "'")
        return response
    
    def _try_strategy(self, strategy: ExtractionStrategy, response: str) -> Optional[ExtractedAnswer]:
        """Try a specific extraction strategy."""
        try:
            if strategy == ExtractionStrategy.JSON_EXACT:
                return self._extract_json_exact(response)
            elif strategy == ExtractionStrategy.JSON_FUZZY:
                return self._extract_json_fuzzy(response)
            elif strategy == ExtractionStrategy.REGEX_PATTERNS:
                return self._extract_regex(response)
            elif strategy == ExtractionStrategy.LETTER_EXTRACTION:
                return self._extract_letter(response)
            elif strategy == ExtractionStrategy.SEMANTIC_MATCHING:
                return self._extract_semantic(response)
            elif strategy == ExtractionStrategy.MULTI_STAGE:
                return self._extract_multi_stage(response)
        except Exception as e:
            logger.debug(f"Strategy {strategy} failed: {e}")
        return None
    
    def _extract_json_exact(self, response: str) -> Optional[ExtractedAnswer]:
        """Extract via exact JSON parsing."""
        try:
            data = json.loads(response)
            for key in ['Answer', 'answer', 'ANSWER', 'Key', 'key', '答案']:
                if key in data:
                    answer = str(data[key]).strip().upper()
                    if answer in self.valid_options:
                        return ExtractedAnswer(
                            answer=answer,
                            confidence=1.0,
                            strategy="json_exact",
                            raw_response=response,
                            match_details={"key": key, "parsed": data}
                        )
        except json.JSONDecodeError:
            pass
        return None
    
    def _extract_json_fuzzy(self, response: str) -> Optional[ExtractedAnswer]:
        """Extract via fuzzy JSON parsing."""
        json_patterns = [
            r'\{[^{}]*"Answer"\s*:\s*"?([A-E])"?[^{}]*\}',
            r'\{[^{}]*"answer"\s*:\s*"?([A-E])"?[^{}]*\}',
            r'\{[^{}]*"Answer"\s*:\s*"([A-E])"[^{}]*\}',
            r'\{[^{}]*"answer"\s*:\s*"([A-E])"[^{}]*\}',
        ]
        
        for pattern in json_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                answer = match.group(1).upper()
                if answer in self.valid_options:
                    return ExtractedAnswer(
                        answer=answer,
                        confidence=0.95,
                        strategy="json_fuzzy",
                        raw_response=response,
                        match_details={"pattern": pattern, "match": match.group(0)}
                    )
        return None
    
    def _extract_regex(self, response: str) -> Optional[ExtractedAnswer]:
        """Extract via regex patterns."""
        for i, pattern in enumerate(self.patterns):
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                answer = match.group(1).upper()
                if answer in self.valid_options:
                    confidence = 0.9 - (i * 0.02)
                    return ExtractedAnswer(
                        answer=answer,
                        confidence=max(confidence, 0.7),
                        strategy="regex_patterns",
                        raw_response=response,
                        match_details={"pattern_index": i, "pattern": pattern}
                    )
        return None
    
    def _extract_letter(self, response: str) -> Optional[ExtractedAnswer]:
        """Extract standalone letter."""
        lines = response.strip().split('\n')
        
        for line in reversed(lines):
            line = line.strip()
            if not line:
                continue
            
            if re.match(r'^[A-E]$', line, re.IGNORECASE):
                return ExtractedAnswer(
                    answer=line.upper(),
                    confidence=0.8,
                    strategy="letter_extraction",
                    raw_response=response,
                    match_details={"line": line}
                )
            
            match = re.match(r'^[A-E][\.\):]\s*$', line, re.IGNORECASE)
            if match:
                return ExtractedAnswer(
                    answer=match.group(0)[0].upper(),
                    confidence=0.75,
                    strategy="letter_extraction",
                    raw_response=response,
                    match_details={"line": line}
                )
        
        last_chars = response.strip()[-5:]
        for char in reversed(last_chars):
            if char.upper() in self.valid_options:
                return ExtractedAnswer(
                    answer=char.upper(),
                    confidence=0.6,
                    strategy="letter_extraction",
                    raw_response=response,
                    match_details={"position": "last_chars"}
                )
        
        return None
    
    def _extract_semantic(self, response: str) -> Optional[ExtractedAnswer]:
        """Extract via semantic matching (placeholder for future implementation)."""
        return None
    
    def _extract_multi_stage(self, response: str) -> Optional[ExtractedAnswer]:
        """Multi-stage extraction combining all strategies."""
        for strategy in [
            ExtractionStrategy.JSON_EXACT,
            ExtractionStrategy.JSON_FUZZY,
            ExtractionStrategy.REGEX_PATTERNS,
            ExtractionStrategy.LETTER_EXTRACTION
        ]:
            result = self._try_strategy(strategy, response)
            if result and result.confidence >= 0.6:
                result.strategy = "multi_stage"
                result.match_details["primary_strategy"] = strategy.value
                return result
        return None


class AnswerMatcher:
    """
    Answer matcher with fuzzy matching and confidence scoring.
    """
    
    @staticmethod
    def match(
        extracted: str,
        correct: str,
        extracted_confidence: float = 1.0
    ) -> MatchResult:
        """
        Match extracted answer against correct answer.
        
        Args:
            extracted: Extracted answer (A-E)
            correct: Correct answer (A-E)
            extracted_confidence: Confidence from extraction
            
        Returns:
            MatchResult with matching details
        """
        if not extracted or not correct:
            return MatchResult(
                is_correct=False,
                confidence=0.0,
                match_type="invalid",
                extracted=extracted or "",
                correct=correct or "",
                details={"error": "Missing answer"}
            )
        
        extracted = extracted.strip().upper()
        correct = correct.strip().upper()
        
        if extracted == correct:
            return MatchResult(
                is_correct=True,
                confidence=extracted_confidence,
                match_type="exact",
                extracted=extracted,
                correct=correct
            )
        
        if extracted == correct.upper() and extracted != correct:
            return MatchResult(
                is_correct=True,
                confidence=0.95 * extracted_confidence,
                match_type="case_insensitive",
                extracted=extracted,
                correct=correct
            )
        
        fuzzy_matches = [
            (r'^([A-E])\.$', r'^\1$', 0.9),
            (r'^([A-E])\)$', r'^\1$', 0.9),
            (r'^([A-E]):$', r'^\1$', 0.9),
            (r'^\(([A-E])\)$', r'^\1$', 0.85),
        ]
        
        for ext_pattern, corr_pattern, conf in fuzzy_matches:
            ext_match = re.match(ext_pattern, extracted)
            if ext_match:
                normalized = ext_match.group(1)
                if normalized == correct:
                    return MatchResult(
                        is_correct=True,
                        confidence=conf * extracted_confidence,
                        match_type="fuzzy",
                        extracted=extracted,
                        correct=correct,
                        details={"pattern": ext_pattern}
                    )
        
        return MatchResult(
            is_correct=False,
            confidence=extracted_confidence,
            match_type="no_match",
            extracted=extracted,
            correct=correct
        )
    
    @staticmethod
    def calculate_score(results: List[MatchResult]) -> Dict[str, Any]:
        """
        Calculate aggregate scores from match results.
        
        Args:
            results: List of match results
            
        Returns:
            Dictionary with aggregate statistics
        """
        if not results:
            return {
                "total": 0,
                "correct": 0,
                "accuracy": 0.0,
                "avg_confidence": 0.0
            }
        
        correct = sum(1 for r in results if r.is_correct)
        total = len(results)
        confidences = [r.confidence for r in results]
        
        return {
            "total": total,
            "correct": correct,
            "incorrect": total - correct,
            "accuracy": correct / total if total > 0 else 0.0,
            "avg_confidence": sum(confidences) / len(confidences) if confidences else 0.0,
            "high_confidence_count": sum(1 for c in confidences if c >= 0.9),
            "low_confidence_count": sum(1 for c in confidences if c < 0.7),
        }


def create_extractor(
    strategy: str = "multi_stage",
    confidence_threshold: float = 0.7,
    custom_patterns: Optional[List[str]] = None
) -> AnswerExtractor:
    """
    Factory function to create an answer extractor.
    
    Args:
        strategy: Primary extraction strategy
        confidence_threshold: Minimum confidence threshold
        custom_patterns: Additional regex patterns
        
    Returns:
        Configured AnswerExtractor instance
    """
    if strategy == "multi_stage":
        strategies = list(ExtractionStrategy)
    else:
        try:
            strategies = [ExtractionStrategy(strategy)]
        except ValueError:
            strategies = [ExtractionStrategy.MULTI_STAGE]
    
    return AnswerExtractor(
        strategies=strategies,
        confidence_threshold=confidence_threshold,
        custom_patterns=custom_patterns
    )
