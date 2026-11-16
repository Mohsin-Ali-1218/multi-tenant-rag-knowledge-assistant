import logging
import asyncio
from typing import List, Dict, Any, Tuple, Optional
from google import genai
from google.genai import types
from backend.app.config import settings

logger = logging.getLogger("multitenant_rag.llm")

def get_genai_client() -> genai.Client:
    return genai.Client(api_key=settings.GEMINI_API_KEY)

async def rewrite_query(chat_history: List[Dict[str, str]], latest_message: str) -> Tuple[str, bool]:
    """
    Rewrites the latest user message into a standalone query using conversation history.
    Returns (rewritten_query, is_degraded).
    """
    if not chat_history:
        logger.info(f"Query rewrite [Fast path] Original: '{latest_message}' | Rewritten: '{latest_message}'")
        return latest_message, False

    if not settings.GEMINI_API_KEY:
        logger.warning("No GEMINI_API_KEY configured for query rewrite. Conversational context may be lost.")
        return latest_message, True

    history_str = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history])
    prompt = f"""Given the following conversation history and a follow-up user message, rewrite the follow-up message into a self-contained, standalone question or request that includes all necessary context from history.

Conversation History:
{history_str}

Follow-up User Message:
{latest_message}

Rules:
- Do NOT answer the question.
- Output ONLY the rewritten standalone question.
- Preserve exact names, numbers, or specific terms.
"""

    try:
        client = get_genai_client()
        # Non-blocking async execution with a configurable timeout
        response = await asyncio.wait_for(
            asyncio.to_thread(
                client.models.generate_content,
                model=settings.GEMINI_MODEL,
                contents=prompt
            ),
            timeout=settings.GEMINI_TIMEOUT_SECONDS
        )
        rewritten = response.text.strip() if response.text else latest_message
        logger.info(f"Query rewrite | Original: '{latest_message}' | Rewritten: '{rewritten}'")
        return rewritten, False
    except Exception as e:
        logger.warning(f"Query rewriting failed with error: {e}. Falling back to original message.", exc_info=True)
        return latest_message, True

tool_search_kb = types.FunctionDeclaration(
    name="search_knowledge_base",
    description="Search the tenant's knowledge base for relevant documents, policies, or FAQs.",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "query": types.Schema(
                type=types.Type.STRING,
                description="The search query or keyword phrase to find matching documents."
            )
        },
        required=["query"]
    )
)

tool_calculate = types.FunctionDeclaration(
    name="calculate",
    description="Evaluate arithmetic mathematical expressions safely (e.g., '450 * 0.15' or '1000 - 250').",
    parameters=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "expression": types.Schema(
                type=types.Type.STRING,
                description="The arithmetic mathematical expression to evaluate."
            )
        },
        required=["expression"]
    )
)

agent_tools = types.Tool(function_declarations=[tool_search_kb, tool_calculate])

GROUNDED_REJECTION_MESSAGE = "I couldn't find this information in your documents."
TEMPORARILY_UNAVAILABLE_MESSAGE = "Answer generation is temporarily unavailable. Please try again later."

def deduplicate_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    unique_sources = []
    seen = set()
    for src in sources:
        raw_page = src.get("page_number")
        page_num = int(raw_page) if raw_page is not None else None
        raw_fn = src.get("filename")
        filename = str(raw_fn) if raw_fn is not None else None
        doc_title = src.get("document_title")
        chunk_text = src.get("chunk_text")

        doc_id = src.get("document_id")
        chunk_idx = src.get("chunk_index")

        if doc_id is not None:
            # Primary identity based on document and chunk identifier
            key = ("id", str(doc_id), chunk_idx if chunk_idx is not None else (chunk_text, page_num))
        else:
            # Fallback key for legacy sources without identifiers: includes filename, page_number, title, and chunk_text
            key = ("legacy", filename, page_num, doc_title, chunk_text)

        if key not in seen:
            seen.add(key)
            unique_sources.append({
                "document_title": doc_title,
                "chunk_text": chunk_text,
                "score": float(src.get("score", 0.0)),
                "filename": filename,
                "page_number": page_num,
            })
    return unique_sources

async def run_rag_agent(
    tenant_id: str,
    rewritten_query: str,
    search_kb_func: Any,
    calculate_func: Any,
) -> Tuple[str, List[Dict[str, Any]], bool]:
    """
    Agent router function that:
    1. Asks Gemini which tool(s) to run (search_knowledge_base, calculate, or direct answer).
    2. Executes requested tools (can call both search & calc in one turn).
    3. Synthesizes final response with cited sources, strictly grounded in retrieved documents.
    4. Rejects unsupported or irrelevant questions with GROUNDED_REJECTION_MESSAGE and empty sources.
    5. Returns (answer, sources, is_degraded).
    """
    sources: List[Dict[str, Any]] = []
    tool_results: List[str] = []

    if not settings.GEMINI_API_KEY:
        logger.warning("No GEMINI_API_KEY configured. Answer generation unavailable.")
        return TEMPORARILY_UNAVAILABLE_MESSAGE, [], True

    try:
        client = get_genai_client()
        config = types.GenerateContentConfig(tools=[agent_tools])
        
        # Step 1: Initial agent call with a non-blocking configurable timeout
        initial_response = await asyncio.wait_for(
            asyncio.to_thread(
                client.models.generate_content,
                model=settings.GEMINI_MODEL,
                contents=f"User Query: {rewritten_query}",
                config=config
            ),
            timeout=settings.GEMINI_TIMEOUT_SECONDS
        )

        function_calls = initial_response.function_calls or []
        
        if not function_calls:
            query_lower = rewritten_query.lower()
            if any(k in query_lower for k in ["calculate", "math", "sum", "refund for", "amount", "%", "+", "-", "*", "/"]) and any(c.isdigit() for c in query_lower):
                import re
                math_match = re.search(r'([\d\.]+\s*[\+\-\*/]\s*[\d\.]+)', rewritten_query)
                if math_match:
                    expr = math_match.group(1)
                    calc_res = calculate_func(expr)
                    tool_results.append(f"Tool 'calculate' result for '{expr}': {calc_res}")

            kb_hits = await search_kb_func(tenant_id, rewritten_query)
            if kb_hits:
                sources.extend(kb_hits)
                formatted_hits = "\n".join([f"- Doc: {h['document_title']}\n  Content: {h['chunk_text']}" for h in kb_hits])
                tool_results.append(f"Knowledge Base Search Results:\n{formatted_hits}")

        for call in function_calls:
            if call.name == "search_knowledge_base":
                search_q = call.args.get("query", rewritten_query)
                hits = await search_kb_func(tenant_id, search_q)
                if hits:
                    sources.extend(hits)
                    formatted_hits = "\n".join([f"- Doc: {h['document_title']}\n  Content: {h['chunk_text']}" for h in hits])
                    tool_results.append(f"Tool 'search_knowledge_base' results for query '{search_q}':\n{formatted_hits}")
                else:
                    tool_results.append(f"Tool 'search_knowledge_base' returned 0 matching results for query '{search_q}'.")
            elif call.name == "calculate":
                expr = call.args.get("expression", "")
                calc_res = calculate_func(expr)
                tool_results.append(f"Tool 'calculate' result for '{expr}': {calc_res}")

        # Step 2: Final synthesis strictly grounded in retrieved knowledge base tools
        if sources:
            tool_context = "\n\n".join(tool_results)
            synthesis_prompt = f"""You are a helpful Multi-Tenant RAG Knowledge Assistant. Answer the user's query accurately using ONLY the provided knowledge base search and tool execution results. 

Strict Grounding Rules:
1. Answer the question using ONLY the facts directly stated in the Knowledge Base Search Results. Do NOT assume, extrapolate, or use outside knowledge.
2. If the Knowledge Base Search Results do NOT contain sufficient information to answer the question, or if they are irrelevant to the user's query, you MUST state exactly: "{GROUNDED_REJECTION_MESSAGE}"
3. Never invent, hallucinate, or extrapolate facts or document titles that are not present in the results.
4. If you cannot answer the question from the documents, do not cite any sources.

Original User Query: {rewritten_query}

Tool Execution Results:
{tool_context}

Please provide a clear, helpful response strictly adhering to the rules above.
"""
            final_resp = await asyncio.wait_for(
                asyncio.to_thread(
                    client.models.generate_content,
                    model=settings.GEMINI_MODEL,
                    contents=synthesis_prompt
                ),
                timeout=settings.GEMINI_TIMEOUT_SECONDS
            )
            answer = final_resp.text.strip() if final_resp.text else GROUNDED_REJECTION_MESSAGE

            rejection_indicators = [
                "i couldn't find this information in your documents",
                "i could not find this information in your documents",
                "not found in your documents",
                "no information found in your documents",
                "not mentioned in the provided documents",
                "not stated in the provided documents",
                "information is not available in the documents",
                "does not contain information",
                "no information is provided in the documents"
            ]
            answer_lower = answer.lower()
            if any(ind in answer_lower for ind in rejection_indicators):
                return GROUNDED_REJECTION_MESSAGE, [], False

            return answer, deduplicate_sources(sources), False
        else:
            calc_results = [r for r in tool_results if "Tool 'calculate'" in r]
            if calc_results:
                return "\n\n".join(calc_results), [], False
            return GROUNDED_REJECTION_MESSAGE, [], False

    except Exception as e:
        logger.error(f"Agent execution failed with error: {e}. Answer generation unavailable.", exc_info=True)
        return TEMPORARILY_UNAVAILABLE_MESSAGE, [], True
