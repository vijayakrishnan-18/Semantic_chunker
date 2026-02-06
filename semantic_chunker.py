import uuid
from typing import List, Dict
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

class SemanticChunkingError(Exception):
    """Raised when the semantic chunker fails to identify boundaries."""
    pass

class SemanticChunker:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", max_tokens: int = 500):
        # Load the model for Cosine Similarity scoring
        self.model = SentenceTransformer(model_name)
        self.max_tokens = max_tokens

    def _get_embedding(self, text: str):
        return self.model.encode([text])

    def clean_transcript(self, text: str) -> str:
        """Step 4: Multi-Modal Mapping - Strip filler words."""
        fillers = ["um", "ah", "uh", "err", "like", "you know"]
        for filler in fillers:
            text = text.replace(f" {filler} ", " ")
        return text.strip()

    def atomize_content(self, content: str, syllabus_lesson: Dict) -> List[Dict]:
        """Step 1 & 2: Objective-Aware Splitting & Sliding Window."""
        try:
            content = self.clean_transcript(content)
            paragraphs = [p.strip() for p in content.split('\n') if p.strip()]
            
            lesson_id = syllabus_lesson.get("lesson_id")
            atoms_metadata = syllabus_lesson.get("atoms", [])
            num_atoms = len(atoms_metadata)
            
            if num_atoms < 1:
                raise SemanticChunkingError("No atoms defined in syllabus.")

            # Feed objectives into the LLM as "anchors" (Requirement 14)
            objectives = [a["learning_objective"] for a in atoms_metadata]
            obj_embeddings = [self._get_embedding(obj) for obj in objectives]

            final_atoms = []
            current_para_idx = 0
            similarity_threshold = 0.05  # Threshold for meaningful similarity difference
            
            for i in range(num_atoms):
                current_atom_paragraphs = []
                target_obj_emb = obj_embeddings[i]
                next_obj_emb = obj_embeddings[i+1] if i+1 < num_atoms else None
                
                while current_para_idx < len(paragraphs):
                    para = paragraphs[current_para_idx]
                    para_emb = self._get_embedding(para)
                    
                    if next_obj_emb is not None:
                        # Calculate Cosine Similarity (Requirement 8)
                        current_sim = cosine_similarity(para_emb, target_obj_emb)[0][0]
                        next_sim = cosine_similarity(para_emb, next_obj_emb)[0][0]
                        
                        # If current para is closer to the NEXT objective, split here (Requirement 25)
                        # Use a threshold to ensure meaningful difference in similarity
                        if (next_sim - current_sim) > similarity_threshold and len(current_atom_paragraphs) > 0:
                            break
                    
                    current_atom_paragraphs.append(para)
                    current_para_idx += 1

                full_text = " ".join(current_atom_paragraphs)
                
                # Step 3: Token Constraint Enforcement (Requirement 18)
                if len(full_text.split()) > self.max_tokens:
                    full_text = " ".join(full_text.split()[:self.max_tokens])

                # Only add non-empty atoms (Requirement 25 - ensure clean breaks)
                if full_text.strip():
                    final_atoms.append({
                        "atom_id": str(uuid.uuid4()),
                        "lesson_id": lesson_id,
                        "content": full_text,
                        "objective": objectives[i]
                    })

            return final_atoms

        except Exception as e:
            raise SemanticChunkingError(f"Chunking failed: {str(e)}")