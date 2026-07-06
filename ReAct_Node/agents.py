import os
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from typing import List, Literal
from pydantic import BaseModel, Field, field_validator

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

    # Initializing the LLM
    llm = ChatGroq(api_key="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",
                   model="llama-3.3-70b-versatile", temperature=0.1)
    
    # Build the Agent
    agent_graph = create_agent (
        model=llm,
        tools=react_tools,
        system_prompt=REACT_SYSTEM_PROMPT
        ,response_format=DiscoveryOutput
    )
    
    return agent_graph

if __name__ == "__main__":
    agent = create_impact_weaver_agent()
    
    default_master_query = "Find the latest funding opportunities, grants, and recent news regarding all sectors of NGOs in India, including social impact, education, healthcare, and rural development."
    
    print(f"Triggering ReAct Node with Master Query: {default_master_query}\n")
    
    inputs = {"messages": [HumanMessage(content=default_master_query)]}

    response = agent.invoke(inputs)
    
    print("\n================= VALIDATED PYDANTIC OUTPUT =================")
    if "structured_response" in response:
        print(response["structured_response"].model_dump_json(indent=2))
    else:
        # Fallback to printing raw message history if parsing state differs
        print(response["messages"][-1].content)

    # for s in agent.stream(inputs, stream_mode="values"):
    #     message = s["messages"][-1]
    #     message.pretty_print()