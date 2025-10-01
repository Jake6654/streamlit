import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import RetrievalQA
from langchain import hub
from langchain_openai import ChatOpenAI
from langchain_pinecone import PineconeVectorStore

st.set_page_config(page_title="소득세 챗봇", page_icon="🤖")

st.title("🤖 소득세 챗봇")
st.caption("소득세에 관련된 모든것을 답변해드립니다!")
# 이경우 엔터를 누를때마다 페이지가 다시 실행되기 때문에 메세지는 초기화 돼
load_dotenv()


# Session State also supports attribute based syntax
if 'message_list' not in st.session_state:
    st.session_state.message_list = []

# the style depends on the "role"
for message in st.session_state.message_list:
   with st.chat_message(message["role"]):
      st.write(message["content"])

def get_ai_message(user_message):
  embedding = OpenAIEmbeddings( model="text-embedding-3-large",)
  index_name = 'tax-markdown-index'
  database = PineconeVectorStore.from_existing_index(index_name=index_name, embedding=embedding)

  llm = ChatOpenAI(model='gpt-5')
  prompt = hub.pull("rlm/rag-prompt")
  retriever = database.as_retriever(search_kwargs={'k':4})

  qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt},
  )
  dictionary = ["사람을 나타내는 표현 -> 거주자"]

  prompt = ChatPromptTemplate.from_template(f"""
    사용자의 질문을 보고, 우리의 사전을 참고해서 사용자의 질문을 변경해주세요.
    만약 변경할 필요가 없다고 판단된다면, 사용자의 질문을 변경하지 않아도 됩니다.
    그런 경우에는 질문만 리턴해주세요
    사전: {dictionary}
    
    질문: {{question}}
""")

  dictionary_chain = prompt | llm | StrOutputParser()
  tax_chain = {"query":dictionary_chain} | qa_chain
  ai_message = tax_chain.invoke({"question": user_message})
  return ai_message["result"] # return only result

if user_question := st.chat_input(placeholder="소득세에 관련된 궁금한 내용들을 말씀해주세요!"):
  with st.chat_message("user"):
    st.write(user_question)
  # add user_question to session
  # whenever user enter a question, it is stored in message_list
  st.session_state.message_list.append({"role": "user", "content": user_question})

  with st.spinner("generating answer"):
      ai_message = get_ai_message(user_question)
      with st.chat_message("ai"):
        st.write(ai_message)
        st.session_state.message_list.append({"role": "ai", "content": ai_message})