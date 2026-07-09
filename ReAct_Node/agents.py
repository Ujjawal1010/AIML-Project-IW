import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from typing import List, Literal
from pydantic import BaseModel, Field, field_validator

load_dotenv()

from prompts import REACT_SYSTEM_PROMPT, config
from tools import react_tools

class ValidLink(BaseModel):
    title: str = Field(
        description="The explicit, clean title of the specific news article or grant webpage."
    )
    url: str = Field(
        description="The strictly valid, verified, non-blacklisted HTTPS URL of the resource."
    )
    type: Literal["news", "grant"] = Field(
        description="Categorization specifying whether the link represents a news event or a grant opportunity."
    )
    context_summary: str = Field(
        description="A concise one-sentence justification detailing why this link passed the quality/relevance filters."
    )
    publish_date: str = Field(
        description = "Publishing date for the article. If a date is not explicitly visible in the snippet, output 'Recent'."
    )

class DiscoveryOutput(BaseModel):
    valid_links: List[ValidLink] = Field(
        description="A verified, structurally validated list of highly relevant links for Indian NGOs. EXTREMELY IMPORTANT: You MUST extract and include ALL valid links found during the search. Do not truncate the list to a few items."
    )

    @field_validator("valid_links")
    @classmethod
    def filter_blacklisted_domains(cls, links: List[ValidLink]) -> List[ValidLink]:
        filtered = []
        for link in links:
            if not any(domain in link.url for domain in config.blacklisted_domains):
                filtered.append(link)
        return filtered

def create_impact_weaver_agent():
    # Creates and compiles the ReAct Agent Graph.

    # Initializing the LLM (via Groq)
    llm = ChatGroq(
        api_key=os.environ["GROQ_API_KEY"],
        model="openai/gpt-oss-120b",
        temperature=0.1,
    )
    
    # Build the Agent without response_format so it is FORCED to research and write out text
    agent_graph = create_agent(
        model=llm,
        tools=react_tools,
        system_prompt=REACT_SYSTEM_PROMPT
    )
    
    return agent_graph, llm

if __name__ == "__main__":
    agent, llm = create_impact_weaver_agent()
    
    default_master_query = (
    "Identify active grant applications, open calls for proposals, corporate CSR funding partnerships, "
    "and time-sensitive non-profit sector regulatory and current affairs news in India from the past week. Evaluate the "
    "relevance of these sources strictly by scanning the titles and text snippets returned by your search tool. "
    "Immediately discard informational guides, generic directories, overview articles, and 'how-to' explainers. "
    "Extract and compile a comprehensive list of all specific, actionable URLs found."
    )
    
    print(f"Triggering ReAct Node with Master Query: {default_master_query}\n")
    
    inputs = {"messages": [HumanMessage(content=default_master_query)]}

    # STEP 1: Let the agent do the research and return a text summary
    print("[SYSTEM LOG] Starting Agent Research Phase...")
    response = agent.invoke(inputs)
    final_text = response["messages"][-1].content
    print("\n================= AGENT RESEARCH OUTPUT =================")
    print(final_text)

    # STEP 2: Use a clean LLM call to parse the researched text into Pydantic
    print("\n[SYSTEM LOG] Parsing research into Pydantic Structured Output...")
    parser_llm = llm.with_structured_output(DiscoveryOutput)
    
    structured_response = parser_llm.invoke(
        f"Extract all the valid links, news, and grants from the following research summary into the required JSON schema. Ensure you extract ALL of them.\n\nResearch Summary:\n{final_text}"
    )
    
    print("\n================= VALIDATED PYDANTIC OUTPUT =================")
    print(structured_response.model_dump_json(indent=2))