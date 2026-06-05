import time

from google import genai

from app.config import GEMINI_API_KEY, GEMINI_CHAT_MODEL
from app.retrieval_service import RetrievalService
from app.conversation_memory import ConversationMemory
from app.logging_config import setup_logger


logger = setup_logger(__name__)


class RAGService:
    """
    Full RAG service:

    1. Fetch previous history from Redis
    2. Create retrieval query
    3. Retrieve chunks from ChromaDB
    4. Send chunks to Gemini
    5. Store new Q&A in Redis
    """

    def __init__(self):
        logger.info("Initializing RAGService...")

        logger.info(f"Gemini chat model: {GEMINI_CHAT_MODEL}")
        self.gemini_client = genai.Client(api_key=GEMINI_API_KEY)

        self.retriever = RetrievalService()
        self.memory = ConversationMemory()

        logger.info("RAGService initialized successfully.")

    def build_history_context(self, history: list[dict]) -> str:
        """
        Convert Redis history into text for Gemini.
        """

        logger.info("Building conversation history context...")

        if not history:
            logger.info("No previous conversation history found.")
            return "No previous conversation history."

        history_parts = []

        for index, item in enumerate(history, start=1):
            history_parts.append(
                f"""
Conversation {index}
User Question:
{item.get("question")}

Assistant Answer:
{item.get("answer")}
"""
            )

        history_context = "\n".join(history_parts)

        logger.info(f"Conversation history context length: {len(history_context)} characters")

        return history_context

    def build_retrieval_query(self, question: str, history: list[dict]) -> str:
        """
        Build query for retrieval.

        For first question, use only current question.
        For follow-up question, include recent conversation history.
        """

        logger.info("Building retrieval query...")

        if not history:
            logger.info("No history found. Using current question only for retrieval.")
            return question

        recent_history = self.build_history_context(history)

        retrieval_query = f"""
Previous conversation:
{recent_history}

Current question:
{question}
"""

        logger.info(f"Retrieval query length: {len(retrieval_query)} characters")

        return retrieval_query

    def build_document_context(self, retrieved_chunks: list[dict]) -> str:
        """
        Convert retrieved chunks into context for Gemini.
        """

        logger.info("Building document context from retrieved chunks...")

        context_parts = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            context_parts.append(
                f"""
Source {index}
Page: {chunk.get("page_number")}
Content:
{chunk.get("content")}
"""
            )

        document_context = "\n".join(context_parts)

        logger.info(f"Document context length: {len(document_context)} characters")

        return document_context

    def build_prompt(
        self,
        question: str,
        conversation_history: str,
        document_context: str,
    ) -> str:
        """
        Build final prompt for Gemini.

        This prompt is designed for insurance-related Q&A.
        It uses conversation history only to understand follow-up questions,
        while using retrieved document context as the main source of truth.
        """

        logger.info("Building final prompt for Gemini...")

        prompt = f"""
    You are an insurance knowledge assistant.

    Your job is to answer insurance-related questions clearly and accurately using the retrieved document context.

    You are answering general insurance questions for users. Do not assume the user is a student.

    IMPORTANT CONTEXT USAGE RULES:

    1. Use the Retrieved Document Context as the primary source of truth.
    2. Use Previous Conversation History to understand the current question when it is a follow-up.
    3. A follow-up question may include words like:
    - "it"
    - "that"
    - "this"
    - "explain more"
    - "give an example"
    - "what about that"
    - "how does it work"
    - "why is it important"
    - "compare both"
    - "tell me in simple words"

    4. If the current question is a follow-up, first understand what the user is referring to from the previous conversation.
    5. Do not repeat the entire previous answer unless needed.
    6. Do not use conversation history as the factual source if the retrieved document context says something different.
    7. If the retrieved document context does not contain enough information to answer, say:
    "I could not find this answer in the provided document context."
    8. If the question is general but related to a previous topic, answer using both:
    - the meaning from conversation history
    - the facts from retrieved document context

    ANSWER STYLE RULES:

    1. Explain in simple, clear English.
    2. Be practical and helpful.
    3. Avoid overly technical language unless the user asks for it.
    4. If the concept is complex, explain it step by step.
    5. Use examples when they help the user understand.
    6. Do not mention that you are using Redis, ChromaDB, embeddings, or Gemini.
    7. Do not make up policy, legal, claim, coverage, or benefit details that are not present in the retrieved context.
    8. If the answer depends on a specific insurance policy, say that the exact answer may depend on the policy wording.

    SOURCE RULES:

    1. At the end of the answer, include the source page numbers from the retrieved context.
    2. If multiple pages are used, list all relevant pages.
    3. If no page number is available, say "Source page not available."

    Previous Conversation History:
    {conversation_history}

    Retrieved Document Context:
    {document_context}

    Current User Question:
    {question}

    Now answer the current user question.
    """

        logger.info(f"Final prompt length: {len(prompt)} characters")

        return prompt

    def call_gemini(self, prompt: str) -> str:
        """
        Invoke Gemini LLM and return answer text.
        """

        logger.info("Calling Gemini LLM now...")

        start_time = time.time()

        response = self.gemini_client.models.generate_content(
            model=GEMINI_CHAT_MODEL,
            contents=prompt,
        )

        end_time = time.time()

        logger.info(f"Gemini response received in {end_time - start_time:.2f} seconds")

        answer = response.text or ""

        logger.info(f"Gemini answer length: {len(answer)} characters")

        return answer

    def answer_question(
        self,
        question: str,
        session_id: str = "student_1",
        top_k: int = 5,
    ) -> dict:
        """
        Main RAG flow with step-by-step logging.
        """

        logger.info("=" * 100)
        logger.info("New RAG request started")
        logger.info(f"Session ID: {session_id}")
        logger.info(f"Question: {question}")
        logger.info(f"Top K: {top_k}")

        total_start_time = time.time()

        # Step 1: Fetch Redis history
        logger.info("STEP 1: Fetching previous conversation history from Redis")
        history = self.memory.get_history(
            session_id=session_id,
            limit=5,
        )

        # Step 2: Build retrieval query
        logger.info("STEP 2: Building retrieval query")
        retrieval_query = self.build_retrieval_query(
            question=question,
            history=history,
        )

        # Step 3: Retrieve chunks from ChromaDB
        logger.info("STEP 3: Retrieving relevant chunks from ChromaDB")
        retrieved_chunks = self.retriever.search(
            question=retrieval_query,
            top_k=top_k,
        )

        if not retrieved_chunks:
            logger.warning("No chunks retrieved from ChromaDB.")

            answer = "I could not find relevant context in the document."
            sources = []

            logger.info("Saving no-context answer to Redis")
            self.memory.save_qa(
                session_id=session_id,
                question=question,
                answer=answer,
                sources=sources,
            )

            return {
                "session_id": session_id,
                "question": question,
                "answer": answer,
                "sources": sources,
            }

        # Step 4: Build prompt pieces
        logger.info("STEP 4: Building conversation history and document context")
        conversation_history = self.build_history_context(history)
        document_context = self.build_document_context(retrieved_chunks)

        # Step 5: Build final prompt
        logger.info("STEP 5: Building final Gemini prompt")
        prompt = self.build_prompt(
            question=question,
            conversation_history=conversation_history,
            document_context=document_context,
        )

        # Step 6: Call Gemini
        logger.info("STEP 6: Sending prompt to Gemini LLM")
        answer = self.call_gemini(prompt)

        # Step 7: Prepare sources
        logger.info("STEP 7: Preparing source metadata")
        sources = []

        for chunk in retrieved_chunks:
            sources.append(
                {
                    "source": chunk.get("source"),
                    "page_number": chunk.get("page_number"),
                    "chunk_index": chunk.get("chunk_index"),
                    "distance": chunk.get("distance"),
                }
            )

        logger.info(f"Prepared {len(sources)} source records")

        # Step 8: Save to Redis
        logger.info("STEP 8: Storing question and LLM answer in Redis")
        self.memory.save_qa(
            session_id=session_id,
            question=question,
            answer=answer,
            sources=sources,
        )

        total_end_time = time.time()

        logger.info(f"RAG request completed in {total_end_time - total_start_time:.2f} seconds")
        logger.info("=" * 100)

        return {
            "session_id": session_id,
            "question": question,
            "answer": answer,
            "sources": sources,
        }

    def get_conversation_history(
        self,
        session_id: str,
        limit: int = 5,
    ) -> list[dict]:
        return self.memory.get_history(
            session_id=session_id,
            limit=limit,
        )


if __name__ == "__main__":
    rag_service = RAGService()

    session_id = "student_2"

    result = rag_service.answer_question(
        question="What is risk?",
        session_id=session_id,
        top_k=5,
    )

    print("\nFinal Answer:")
    print(result["answer"])

    print("\nSources:")
    for source in result["sources"]:
        print(
            f"- {source['source']}, "
            f"Page {source['page_number']}, "
            f"Chunk {source['chunk_index']}, "
            f"Distance {source['distance']}"
        )