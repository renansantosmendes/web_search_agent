# web_search_agent

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-0.139.2-009688?logo=fastapi&logoColor=white) ![uvicorn](https://img.shields.io/badge/uvicorn-0.51.0-499848) ![langchain-openai](https://img.shields.io/badge/langchain--openai-in_use-1C3C3C?logo=langchain&logoColor=white) ![deepagents](https://img.shields.io/badge/deepagents-0.6.12-1C3C3C) ![Langfuse](https://img.shields.io/badge/Langfuse-4.14.1-000000) ![pytest](https://img.shields.io/badge/pytest-in_use-0A9EDC?logo=pytest&logoColor=white) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-3.3.4-4169E1?logo=postgresql&logoColor=white) ![Vercel](https://img.shields.io/badge/Vercel-deploy-000000?logo=vercel&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI-2088FF?logo=githubactions&logoColor=white)

## Architecture overview

```mermaid
flowchart LR
    repo["web_search_agent"]
    repo --> d0["large_tool_results/"]
    repo --> d1["skills/"]
    repo --> d2["tests/"]
    repo --> d3["tools/"]
```
