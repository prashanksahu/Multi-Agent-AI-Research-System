from agents import build_search_agent,build_reader_agent,writer_chain,critic_chain

from rich import print

def run_research_pipeline(topic:str) -> dict:
    state_memory = {}

    #search agent working
    print("\n" + "="*20)
    print("Search agent is working....")
    print("="*20)

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages" : [("user",f"Find recent, reliable and detailed information about: {topic}")]
    })

    state_memory["search_result"]=search_result['messages'][-1].content

    print("\n search result ", state_memory['search_result'])

    #reader agent working
    print("\n" + "="*20)
    print("Reader agent is scraping top resources....")
    print("="*20)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages" : [('user',f"Based on the following search results about {topic}, pick the most relevant url and scrap it for deeper content.\n\n"f"Search Results:\n{state_memory['search_result'][:800]}")]
    })

    state_memory['scraped_content'] = reader_result['messages'][-1].content

    print("\nScraped content\n",state_memory['scraped_content'])
                        
    #writer chain working
    print("\n" + "="*20)
    print("Writer chain is working....")
    print("="*20)

    combine_research = (f"SEARCH RESULTS : \n {state_memory['search_result']}\n\n"f"DETAILED SCRAPED CONTENT : \n {state_memory['scraped_content']}")

    state_memory['report'] = writer_chain.invoke({'topic':topic,'research':combine_research})

    print('\n Final Report\n',state_memory['report'])

    #critic report
    print("\n" + "="*20)
    print("Critic chain is working....")
    print("="*20)

    state_memory['feedback'] = critic_chain.invoke({'report': state_memory['report']})

    print(f"\n Critic Report \n",state_memory['feedback'])

    return state_memory

if __name__ == "__main__":
    topic = input("\nEnter the topic: ")
    run_research_pipeline(topic)