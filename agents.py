from langchain_mistralai import ChatMistralAI
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from tools import web_search_tool,scrape_url_tool

from dotenv import load_dotenv
load_dotenv()

llm_model = ChatMistralAI(model_name="mistral-small-2506", temperature=0)

def build_search_agent():
    return create_agent(model=llm_model,tools=[web_search_tool])

def build_reader_agent():
    return create_agent(model=llm_model,tools=[scrape_url_tool])


writer_prompt = ChatPromptTemplate.from_messages([
    ('system',"You are an expert reasearch writer. Write clear, structured and insightful report"),
    ('human','''Write a detailed research report on the topic below.
       Topic: {topic}
                                                                                                                                                  
        Research Gathered: {research}
                                                                                                                                                  
        Structure the report as:
        --Introduction
        --Key findings(minimum 3 well explained points)
        --Conclusion
        --Sources(list all URLs found in the research)
                                                                                                                                                  
        Be detailed, factual, and professional''')
        ]
)

writer_chain = writer_prompt | llm_model | StrOutputParser()

critic_prompt = ChatPromptTemplate(
    [
        ('system','You are a sharp and constructive research critic. Be honest and specific'),
        ('human','''Review the research report below and evaluate it strictly.
         
         Report: {report}
         
         Respond in this exact format: 
         Score: X/10
         Strengths:
         -...
         -...
         -...
         
         Areas to improve:
         -...
         -...
         -...
         
         One line verdict:
         ....
         ''')
    ]
)

critic_chain = critic_prompt | llm_model | StrOutputParser()
