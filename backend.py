from __future__ import annotations

import utils.transport
import utils.session
import json
import re
from typing import Any, Dict, Iterable, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import time
import requests
try:
    from openai import OpenAI
except Exception:
    OpenAI = None



# FastAPI app
app = FastAPI(title="Search & Query Generation API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exceptions
class TavilyError(Exception):
    pass

# Request/Response Models
class SearchRequest(BaseModel):
    query: str
    search_depth: str = "basic"
    include_domains: Optional[List[str]] = None
    exclude_domains: Optional[List[str]] = None
    max_results: int = 5
    include_answer: bool = True
    include_images: bool = False
    include_raw_content: bool = False
    timeout: float = 30.0

class GenerateQueriesRequest(BaseModel):
    transcript: str

class QueryPair(BaseModel):
    user_query: str
    competitor_query: str

# Tavily Search Functions
def _post(path: str, payload: dict, timeout: float = 30.0) -> Dict[str, Any]:
    url = f"{TAVILY_BASE_URL}{path}"
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload, headers={"Content-Type": "application/json"})
    if resp.status_code >= 400:
        raise TavilyError(f"Tavily API error {resp.status_code}: {resp.text}")
    try:
        return resp.json()
    except Exception as e:
        raise TavilyError(f"Invalid JSON from Tavily: {e}")

def tavily_search(
    query: str,
    search_depth: str = "basic",
    include_domains: Optional[Iterable[str]] = None,
    exclude_domains: Optional[Iterable[str]] = None,
    max_results: int = 5,
    include_answer: bool = True,
    include_images: bool = False,
    include_raw_content: bool = False,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    if not query or not query.strip():
        raise ValueError("query must be a non-empty string")

    payload: Dict[str, Any] = {
        "api_key": TAVILY_API_KEY,
        "query": query.strip(),
        "search_depth": search_depth,
        "max_results": max(1, int(max_results)),
        "include_answer": bool(include_answer),
        "include_images": bool(include_images),
        "include_raw_content": bool(include_raw_content),
    }
    if include_domains is not None:
        payload["include_domains"] = list(include_domains)
    if exclude_domains is not None:
        payload["exclude_domains"] = list(exclude_domains)

    return _post("/search", payload, timeout=timeout)

# OpenAI Query Generation Functions
def _build_prompt(transcript: str) -> str:
    return (
        "Given this interview transcript, list the 5 most relevant search queries "
        "that would help a product manager at Tavily (a search API company that provides AI optimized search solutions for AI agents) research solutions or validation for the problems mentioned. "
        "For each query, also create 1 competitor-oriented variant (e.g., 'competitors dealing with ___').\n"
        "Return JSON [{user_query, competitor_query}] with exactly 5 items, no extra commentary.\n\n"
        f"Transcript:\n{transcript.strip()}"
    )

def _parse_json_response(text: str) -> List[Dict[str, str]]:
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return _normalize_items(data)
    except Exception:
        pass

    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        try:
            data = json.loads(match.group(1))
            if isinstance(data, list):
                return _normalize_items(data)
        except Exception:
            pass

    match = re.search(r"\[(?:.|\n)*\]", text)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, list):
                return _normalize_items(data)
        except Exception:
            pass

    return []

def _normalize_items(items: List[dict]) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        uq = str(item.get("user_query", "")).strip()
        cq = str(item.get("competitor_query", "")).strip()
        if uq and cq:
            normalized.append({"user_query": uq, "competitor_query": cq})
        if len(normalized) >= TARGET_COUNT:
            break
    return normalized

def _openai_generate(transcript: str) -> List[Dict[str, str]]:
    try:
        client = OpenAI(api_key=OPENAI_KEY)
        prompt = _build_prompt(transcript)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        text = resp.choices[0].message.content or ""
        parsed = _parse_json_response(text)
        return parsed[:TARGET_COUNT]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OpenAI API error: {str(e)}")

# API Endpoints
@app.get("/")
async def root():
    return {
        "message": "Search & Query Generation API",
        "endpoints": {
            "POST /search": "Search using Tavily API",
            "POST /generate-queries": "Generate search queries from transcript using OpenAI",
            "POST /process-transcript": "Complete workflow: generate queries and search for each"
        }
    }

@app.post("/search")
async def search_endpoint(request: SearchRequest):
    """
    Search using Tavily API.
    
    Returns search results based on the provided query and parameters.
    """
    try:
        results = tavily_search(
            query=request.query,
            search_depth=request.search_depth,
            include_domains=request.include_domains,
            exclude_domains=request.exclude_domains,
            max_results=request.max_results,
            include_answer=request.include_answer,
            include_images=request.include_images,
            include_raw_content=request.include_raw_content,
            timeout=request.timeout,
        )
        return {"success": True, "data": results}
    except TavilyError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/generate-queries", response_model=List[QueryPair])
async def generate_queries_endpoint(request: GenerateQueriesRequest):
    """
    Generate search query pairs from a transcript using OpenAI.
    
    Returns 5 pairs of user queries and competitor queries.
    """
    if not request.transcript or not request.transcript.strip():
        raise HTTPException(status_code=400, detail="Transcript cannot be empty")
    
    if OpenAI is None:
        raise HTTPException(status_code=500, detail="OpenAI library not installed")
    
    queries = _openai_generate(request.transcript)
    
    if not queries:
        raise HTTPException(status_code=500, detail="Failed to generate queries")
    
    return queries

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy"}

def send_filename(filename: str):
    if not filename:
        print("❌ Filename is empty")
        return {"status": "error", "message": "Filename empty"}

    payload = {"file": filename}  # Always define payload first
    try:
        resp = requests.post("http://127.0.0.1:6000/receive-filename", json=payload, timeout=1000)
        try:
            resp_json = resp.json()
        except Exception:
            resp_json = {"text": resp.text}
        print(f"✅ Sent filename to server, status {resp.status_code}")
        return {"status": "ok", "response": resp_json}
    except Exception as e:
        print(f"❌ Failed to send filename: {e}")
        return {"status": "error", "message": str(e)}
    
@app.post("/process-transcript")
async def process_transcript_endpoint(request: GenerateQueriesRequest):
    print("recieved request")
    """
    Complete workflow:
    1. Receive transcript
    2. Generate 5 query pairs using OpenAI
    3. Search Tavily for each query (both user_query and competitor_query)
    4. Return combined results in one big JSON
    """
    if not request.transcript or not request.transcript.strip():
        raise HTTPException(status_code=400, detail="Transcript cannot be empty")
    
    if OpenAI is None:
        raise HTTPException(status_code=500, detail="OpenAI library not installed")
    
    try:
        # Step 1: Generate queries from transcript
        print(request.transcript)
        query_pairs = _openai_generate(request.transcript)

        if not query_pairs:
            raise HTTPException(status_code=500, detail="Failed to generate queries")
        
        # Step 2: Search Tavily for each query
        results = {
            "transcript": request.transcript,
            "generated_queries": query_pairs,
            "search_results": []
        }
        
        for idx, pair in enumerate(query_pairs):
            pair_result = {
                "query_pair_index": idx + 1,
                "user_query": pair["user_query"],
                "competitor_query": pair["competitor_query"],
                "user_query_results": None,
                "competitor_query_results": None,
                "errors": []
            }
            
            # Search for user_query
            try:
                user_results = tavily_search(
                    query=pair["user_query"],
                    max_results=5,
                    include_answer=True,
                    search_depth="basic"
                )
                pair_result["user_query_results"] = user_results
            except Exception as e:
                pair_result["errors"].append(f"User query search failed: {str(e)}")
            
            # Search for competitor_query
            try:
                competitor_results = tavily_search(
                    query=pair["competitor_query"],
                    max_results=5,
                    include_answer=True,
                    search_depth="basic"
                )
                pair_result["competitor_query_results"] = competitor_results
            except Exception as e:
                pair_result["errors"].append(f"Competitor query search failed: {str(e)}")
            
            results["search_results"].append(pair_result)
        
            # Attempt to save the results JSON to the weave_hacks folder (timestamped)
            try:
                save_dir = os.path.dirname(__file__) or "."
                ts = int(time.time())
                filename = f"process_transcript_results_{ts}.json"
                save_path = os.path.join(save_dir, filename)
                with open(save_path, "w", encoding="utf-8") as fh:
                    json.dump(results, fh, indent=2)
                print(f"✅ Saved process_transcript results to: {save_path}")
                send_filename(filename)
            except Exception as e:
                # Log but do not fail the endpoint
                print(f"⚠️ Failed to save results to file: {e}")



            

            return {
                "success": True,
                "data": results,
                "total_queries": len(query_pairs),
                "total_searches": len(query_pairs) * 2
            }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)