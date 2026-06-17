from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = OpenAI(temperature=0.7)

def generate_restaurant_name_and_items(cuisine):
    prompt_name = PromptTemplate(
        input_variables=['cuisine'],
        template="I want to open a restaurant for {cuisine} food. Suggest a fancy name for this."
    )

    prompt_items = PromptTemplate(
        input_variables=['restaurant_name'],
        template="Suggest some menu items for {restaurant_name}. Return it as a comma separated string."
    )

    # Modern LCEL chain
    name_chain = prompt_name | llm | StrOutputParser()
    food_items_chain = prompt_items | llm | StrOutputParser()

    restaurant_name = name_chain.invoke({"cuisine": cuisine})
    menu_items = food_items_chain.invoke({"restaurant_name": restaurant_name})

    return {
        "restaurant_name": restaurant_name.strip(),
        "menu_items": menu_items.strip()
    }

if __name__ == "__main__":
    print(generate_restaurant_name_and_items("Italian"))