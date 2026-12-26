from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

load_dotenv()


def main():
    information = """
    In August 2023, Cyndi Wang joined Sony Music, entering into a strategic collaboration with Sony Music to jointly build Cyndi Wang's music landscape; on September 23 and 24, Cyndi Wang launched the first stop of the "SUGAR HIGH World Tour" at Taipei Arena, and subsequently toured in multiple cities including Shanghai, Wuxi, and Fuzhou; on October 12, Cyndi Wang released her 13th album "BITE BACK", which includes 10 songs such as "BITE BACK" and "SUGAR HIGH"; the album topped more than 60 charts across Asia, including radio and digital charts, and became the top-selling female artist in Taiwan in annual record sales for 2023. With this album, Cyndi Wang won awards including the Hito Music Awards Most Popular Female Singer, Hito Champion King, and Hito Annual Top 10 Mandarin Songs; on December 2, the music and cultural inheritance program "Sound of Life: Family Carnival", jointly launched by Hunan TV and Mango TV and featuring Cyndi Wang, aired; on December 8, "Wish", the Chinese-language theme song of the same name from Disney's animated film "Wish", performed by Cyndi Wang, was released online; on December 31, Cyndi Wang participated in the 2023-2024 Zhejiang TV New Year's Eve Gala, performing the song "BITE BACK + Rainbow's Smile".“Sweetness” has been the most distinctive label of Cyndi Wang since her debut, without any confusion about being constrained by it, because she wholeheartedly recognizes that sweetness is an innate part of herself. Her singing has accompanied many young boys and girls through one period of youth after another. From “When You,” “Love You,” and “The First Person I Loved” to “Honey” and “Curved Eyelashes,” at least one representative work that remains in the youthful memories of the post-80s and post-90s generations appears on each of Cyndi Wang's first few albums. Many of her fans describe her as “the only remaining sweet-but-not-cloying female voice in the Chinese-language music scene.” As she moved from an inexperienced newcomer to a stage of early maturity, Cyndi Wang’s “sweetness” has already become deeply rooted in people's hearts. 
    """
    summary_template = """
    given the information {information} about a person I want you to create:
    1. A short summary
    2. two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variable=["information"], template=summary_template
    )

    llm = ChatGoogleGenerativeAI(model="gemini-helium", thinking_level="low")
    # llm = ChatOllama(temperature=0, model="gemma3:270m")
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.text)


if __name__ == "__main__":
    main()
