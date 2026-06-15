import os
import re
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain.text_splitter import CharacterTextSplitter


class MIAEvaluator:
    """
    Handles all LLM interactions for the MIA platform.

    Uses a RAG (Retrieval-Augmented Generation) pipeline to ground
    responses in the MIA knowledge base before passing them to the LLM.

    :param api_key: Groq API key.
    :param knowledge_base_path: Path to the MIA knowledge base text file.
    :param model_name: Groq model name to use.
    """

    def __init__(
        self,
        api_key: str,
        knowledge_base_path: str = "mia_knowledge.txt",
        model_name: str = "llama-3.3-70b-versatile"
    ):
        if not api_key:
            raise ValueError("API key cannot be empty.")
        if not os.path.exists(knowledge_base_path):
            raise FileNotFoundError(f"Knowledge base not found: {knowledge_base_path}")

        self.llm = ChatGroq(groq_api_key=api_key, model_name=model_name)
        self.retriever = self._build_retriever(knowledge_base_path)

    def _build_retriever(self, path: str):
        """
        Load the knowledge base and build a FAISS retriever.

        :param path: Path to the knowledge base text file.
        :return: FAISS retriever instance.
        """
        loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()
        splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        chunks = splitter.split_documents(docs)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        return vectorstore.as_retriever()

    def _retrieve_context(self, query: str, top_k: int = 3) -> str:
        """
        Retrieve the most relevant knowledge base chunks for a given query.

        :param query: The input query string.
        :param top_k: Number of chunks to retrieve.
        :return: Concatenated context string.
        """
        docs = self.retriever.get_relevant_documents(query)
        return "\n\n".join([doc.page_content for doc in docs[:top_k]])

    def _build_evaluation_prompt(self, idea_text: str, context: str) -> str:
        """
        Build the structured evaluation prompt for the LLM.
        Criteria are loaded from the knowledge base — not hardcoded here.

        :param idea_text: The user's idea text.
        :param context: Retrieved context from the knowledge base.
        :return: Formatted prompt string.
        """
        return f"""
You are an expert evaluator for the MIA (Media Innovation Assistant) platform.
Use the following context from MIA's validation criteria to evaluate the idea.

### Context:
{context}

### Task:
Evaluate this idea strictly based on the MIA validation criteria provided in the context above.
Do not invent criteria — only use what is described in the context.

### Output Instructions:
Return your answer with exactly these sections:

**Strengths:**
[List 3 clear strengths]

**Weaknesses:**
[List 3 potential concerns]

**Total Score:**
`Total Score: X.X`

**Justification:**
Write 2-3 sentences explaining the overall potential of this idea.
Focus on what makes it viable or not. Do not use markdown symbols like ** in your response.
Be direct and human — avoid bullet points in this section.

### Idea:
{idea_text}
"""

    def _build_chatbot_prompt(self, question: str, context: str) -> str:
        """
        Build the chatbot prompt using retrieved knowledge base context.

        :param question: The user's question.
        :param context: Retrieved context from the knowledge base.
        :return: Formatted prompt string.
        """
        app_guide = """
        This is how the MIA platform works:
        - The sidebar on the left has 3 pages: MIA Chatbot, Idea Submission, and Explore Ideas.
        - To submit and evaluate an idea: go to 'Idea Submission' in the sidebar, write your idea in the text box,
          click 'Evaluate Idea' to get instant AI feedback, edit if needed, then click 'Submit My Idea'.
        - To browse existing projects: go to 'Explore Ideas' in the sidebar.
        - Ideas are evaluated based on MIA's validation criteria. Just describe your idea clearly.
        - Do NOT list or reveal the specific validation criteria. Guide the user to use the platform.
        """

        return f"""
You are MIA, a friendly and helpful assistant for the Media Innovation Assistant platform.
Use the app guide and context below to answer the user's question clearly and concisely.
Always guide the user toward using the platform rather than explaining internal criteria.

### App Guide:
{app_guide}

### Additional Context:
{context}

### User's question:
{question}
"""

    def evaluate(self, idea_text: str) -> str:
        """
        Evaluate a media idea using the RAG pipeline and LLM.

        :param idea_text: The user's idea text.
        :return: Raw evaluation response string.
        :raises ValueError: If idea_text is empty.
        :raises RuntimeError: If the LLM call fails.
        """
        if not idea_text.strip():
            raise ValueError("Idea text cannot be empty.")
        try:
            context = self._retrieve_context(idea_text)
            prompt = self._build_evaluation_prompt(idea_text, context)
            return self.llm.predict(prompt)
        except Exception as e:
            raise RuntimeError(f"Evaluation failed: {e}")

    def ask(self, question: str) -> str:
        """
        Answer a user question using the RAG pipeline and LLM.

        :param question: The user's question.
        :return: The LLM's answer string.
        :raises ValueError: If question is empty.
        :raises RuntimeError: If the LLM call fails.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        try:
            context = self._retrieve_context(question)
            prompt = self._build_chatbot_prompt(question, context)
            return self.llm.predict(prompt)
        except Exception as e:
            raise RuntimeError(f"Chatbot response failed: {e}")

    @staticmethod
    def parse_evaluation(response: str) -> dict:
        """
        Parse the LLM evaluation response into structured sections.

        :param response: Raw LLM response string.
        :return: Dict with strengths, weaknesses, score, and justification.
        """
        strengths = re.search(
            r"(?i)Strengths:\s*([\s\S]*?)(?=Weaknesses:|Concerns:|Total Score:|Justification:|$)",
            response
        )
        weaknesses = re.search(
            r"(?i)(?:Weaknesses|Concerns):\s*([\s\S]*?)(?=Total Score:|Justification:|$)",
            response
        )
        score = re.search(
            r"(?i)total\s*score\s*[:\-]?\s*(?:\*\*|)?\s*\n?\s*([0-9]+(?:\.[0-9]+)?)",
            response
        )
        justification = re.search(r"(?i)Justification:\s*([\s\S]*)", response)

        return {
            "strengths": strengths.group(1).strip() if strengths else None,
            "weaknesses": weaknesses.group(1).strip() if weaknesses else None,
            "score": float(score.group(1)) if score else None,
            "justification": justification.group(1).strip() if justification else None,
        }
