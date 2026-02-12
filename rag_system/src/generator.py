"""
Generation module for producing answers using retrieved context and LLMs.

This module provides functionality to generate contextual answers using OpenAI's API
or HuggingFace transformers, with proper prompt engineering for RAG systems.
"""

import logging
from typing import List, Dict, Any, Optional, Union
import openai
from openai import OpenAI

from .config import config

logger = logging.getLogger(__name__)


class Generator:
    """
    Text generation system using LLMs for RAG-based question answering.
    """
    
    def __init__(self, api_key: str = None, model_name: str = None, 
                 max_tokens: int = None, temperature: float = None):
        """
        Initialize the generator.
        
        Args:
            api_key (str): OpenAI API key (uses config default if None)
            model_name (str): Model name (uses config default if None)
            max_tokens (int): Maximum tokens in response (uses config default if None)
            temperature (float): Generation temperature (uses config default if None)
        """
        self.api_key = api_key or config.openai_api_key
        self.model_name = model_name or config.openai_model
        self.max_tokens = max_tokens or config.max_tokens
        self.temperature = temperature or config.temperature
        
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")
        
        # Initialize OpenAI client with minimal parameters
        try:
            self.client = OpenAI(
                api_key=self.api_key,
                timeout=60.0
            )
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {str(e)}")
            raise RuntimeError(f"Could not initialize OpenAI client: {str(e)}")
        
        logger.info(f"Initialized generator with model: {self.model_name}")
    
    def generate_answer(self, context: str, query: str, 
                       retrieved_docs: List[Dict[str, Any]] = None) -> str:
        """
        Generate an answer based on retrieved context and query.
        
        Args:
            context (str): Retrieved context text
            query (str): User's question
            retrieved_docs (List[Dict[str, Any]]): Optional list of retrieved documents
                                                  for additional context
            
        Returns:
            str: Generated answer
            
        Raises:
            ValueError: If context or query is empty
            RuntimeError: If generation fails
        """
        if not context or not context.strip():
            return "I don't know. No relevant context was found to answer your question."
        
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        try:
            # Create the prompt
            prompt = self._create_rag_prompt(context, query, retrieved_docs)
            
            logger.info(f"Generating answer for query: '{query[:50]}...'")
            
            # Generate response using OpenAI
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self._get_system_prompt()},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=0.9,
                frequency_penalty=0.0,
                presence_penalty=0.0
            )
            
            answer = response.choices[0].message.content.strip()
            
            logger.info("Successfully generated answer")
            return answer
            
        except Exception as e:
            logger.error(f"Failed to generate answer: {str(e)}")
            raise RuntimeError(f"Answer generation failed: {str(e)}")
    
    def generate_answer_with_sources(self, query: str, 
                                   retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate answer with source attribution.
        
        Args:
            query (str): User's question
            retrieved_docs (List[Dict[str, Any]]): Retrieved documents with metadata
            
        Returns:
            Dict[str, Any]: Answer with sources and metadata
        """
        if not retrieved_docs:
            return {
                'answer': "I don't know. No relevant information was found to answer your question.",
                'sources': [],
                'confidence': 0.0,
                'has_answer': False
            }
        
        # Combine context from retrieved documents
        context_parts = []
        sources = []
        
        for i, doc in enumerate(retrieved_docs):
            text = doc.get('text', '').strip()
            if text:
                context_parts.append(f"[Source {i+1}]: {text}")
                sources.append({
                    'index': i + 1,
                    'text': text,
                    'similarity_score': doc.get('score', 0.0),
                    'chunk_id': doc.get('chunk_id', ''),
                    'source': doc.get('source', 'unknown'),
                    'metadata': doc.get('metadata', {})
                })
        
        context = "\n\n".join(context_parts)
        
        # Generate answer
        answer = self.generate_answer(context, query, retrieved_docs)
        
        # Determine confidence and whether answer was found
        has_answer = not any(phrase in answer.lower() for phrase in [
            "i don't know", "i cannot", "no information", "not mentioned", "unclear"
        ])
        
        confidence = self._estimate_confidence(answer, retrieved_docs)
        
        return {
            'answer': answer,
            'sources': sources,
            'confidence': confidence,
            'has_answer': has_answer,
            'model_used': self.model_name
        }
    
    def _create_rag_prompt(self, context: str, query: str, 
                          retrieved_docs: List[Dict[str, Any]] = None) -> str:
        """
        Create a well-formatted RAG prompt.
        
        Args:
            context (str): Retrieved context
            query (str): User question
            retrieved_docs (List[Dict[str, Any]]): Retrieved documents
            
        Returns:
            str: Formatted prompt
        """
        prompt = f"""Context information:
{context}

Question: {query}

Based on the provided context, please answer the question. 

Important instructions:
- Only use information from the provided context
- If the answer is not in the context, say "I don't know"
- Be specific and cite relevant parts of the context
- Provide a clear and concise answer
- If multiple sources support the answer, mention that"""
        
        if retrieved_docs and len(retrieved_docs) > 1:
            prompt += f"\n- There are {len(retrieved_docs)} relevant sources provided"
        
        return prompt
    
    def _get_system_prompt(self) -> str:
        """
        Get the system prompt for the LLM.
        
        Returns:
            str: System prompt
        """
        return """You are a helpful assistant that answers questions based only on the provided context. 

Key guidelines:
1. Only use information explicitly stated in the context
2. Do not use any external knowledge or assumptions
3. If the context doesn't contain enough information to answer the question, say "I don't know"
4. Be precise and avoid speculation
5. When possible, quote or reference specific parts of the context
6. Keep answers concise but complete
7. If the context is ambiguous, acknowledge the ambiguity"""
    
    def _estimate_confidence(self, answer: str, 
                           retrieved_docs: List[Dict[str, Any]]) -> float:
        """
        Estimate confidence in the generated answer.
        
        Args:
            answer (str): Generated answer
            retrieved_docs (List[Dict[str, Any]]): Retrieved documents
            
        Returns:
            float: Confidence score between 0 and 1
        """
        if not retrieved_docs:
            return 0.0
        
        # Factors for confidence estimation
        confidence_score = 0.0
        
        # Factor 1: Number of retrieved documents
        if len(retrieved_docs) >= 3:
            confidence_score += 0.2
        elif len(retrieved_docs) >= 2:
            confidence_score += 0.1
        
        # Factor 2: Average similarity score
        avg_similarity = sum(doc.get('score', 0) for doc in retrieved_docs) / len(retrieved_docs)
        confidence_score += min(avg_similarity * 0.5, 0.4)
        
        # Factor 3: Answer characteristics
        if "I don't know" in answer:
            confidence_score = 0.1
        elif len(answer.split()) > 10:  # Substantive answer
            confidence_score += 0.2
        
        # Factor 4: Consistency indicators
        if any(phrase in answer.lower() for phrase in ['according to', 'based on', 'mentioned that']):
            confidence_score += 0.1
        
        return min(confidence_score, 1.0)
    
    def generate_multiple_answers(self, query: str, contexts: List[str], 
                                num_answers: int = 3) -> List[Dict[str, Any]]:
        """
        Generate multiple answer candidates for comparison.
        
        Args:
            query (str): User question
            contexts (List[str]): Different context combinations
            num_answers (int): Number of answer variations to generate
            
        Returns:
            List[Dict[str, Any]]: Multiple answer candidates with metadata
        """
        answers = []
        
        for i, context in enumerate(contexts[:num_answers]):
            try:
                # Vary temperature for different answers
                temp = self.temperature + (i * 0.1)
                
                # Temporarily change temperature
                original_temp = self.temperature
                self.temperature = min(temp, 1.0)
                
                answer = self.generate_answer(context, query)
                
                answers.append({
                    'answer': answer,
                    'context_index': i,
                    'temperature_used': self.temperature,
                    'context_preview': context[:200] + "..." if len(context) > 200 else context
                })
                
                # Restore original temperature
                self.temperature = original_temp
                
            except Exception as e:
                logger.warning(f"Failed to generate answer variant {i}: {str(e)}")
                continue
        
        return answers
    
    def validate_answer_quality(self, answer: str, query: str, context: str) -> Dict[str, Any]:
        """
        Validate the quality of a generated answer.
        
        Args:
            answer (str): Generated answer
            query (str): Original question
            context (str): Context used for generation
            
        Returns:
            Dict[str, Any]: Quality assessment
        """
        quality_assessment = {
            'is_relevant': True,
            'uses_context': True,
            'appropriate_length': True,
            'has_uncertainty': False,
            'quality_score': 1.0,
            'issues': []
        }
        
        answer_lower = answer.lower()
        
        # Check for "I don't know" responses
        if any(phrase in answer_lower for phrase in ["i don't know", "no information", "not mentioned"]):
            quality_assessment['has_uncertainty'] = True
            quality_assessment['quality_score'] -= 0.3
        
        # Check length appropriateness
        if len(answer.split()) < 5:
            quality_assessment['appropriate_length'] = False
            quality_assessment['issues'].append("Answer too short")
            quality_assessment['quality_score'] -= 0.2
        
        elif len(answer.split()) > 200:
            quality_assessment['appropriate_length'] = False
            quality_assessment['issues'].append("Answer too long")
            quality_assessment['quality_score'] -= 0.1
        
        # Check if answer seems to use context
        if len(set(answer_lower.split()) & set(context.lower().split())) < 3:
            quality_assessment['uses_context'] = False
            quality_assessment['issues'].append("May not use provided context")
            quality_assessment['quality_score'] -= 0.4
        
        quality_assessment['quality_score'] = max(quality_assessment['quality_score'], 0.0)
        
        return quality_assessment