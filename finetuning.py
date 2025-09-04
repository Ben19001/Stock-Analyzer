import random 
import os
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.openai_like import OpenAILike
from llama_index.llms.google_genai import GoogleGenAI
from dotenv import load_dotenv
from llama_index.core.evaluation import generate_question_context_pairs
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.llms.huggingface_api import HuggingFaceInferenceAPI
from multiprocessing import Process
from llm import llm




class finetuning:
    def __init__(self, collection, query, embedding_model):
        load_dotenv()
        self.collection = collection
        self.embedding_model = embedding_model
        self.query = query

    def create_nodes(self):
        collection = list(self.collection.find())
        parser = SentenceSplitter()
        training_length = int(320 * 0.8) #change length later
        train_doc_list = []
        validation_doc_list = []
        random.shuffle(collection)
        for idx, doc in enumerate(collection[:320]):
            text = doc["text"]
            #print(text)
            langchain_doc = Document(text=text)
            if(langchain_doc.text == ""):
                print("Empty Document\n")


            if idx < training_length:
                train_doc_list.append(langchain_doc)
            else:
                validation_doc_list.append(langchain_doc)
        train_nodes = parser.get_nodes_from_documents(train_doc_list)
        validation_nodes = parser.get_nodes_from_documents(validation_doc_list)
        print(f"validation nodes: {len(validation_doc_list)}")
        print("successfully created training and validation nodes!")
        return train_nodes, validation_nodes

    def create_datasets(self):
        collection = list(self.collection.find())
        training_length = int(320 * 0.8) #change length later
        train_doc_list = []
        validation_doc_list = []
        random.shuffle(collection)
        for idx, doc in enumerate(collection[:320]):
            text = doc["text"]
            if idx < training_length:
                train_doc_list.append(text)
            else:
                validation_doc_list.append(text)
        # train_nodes = parser.get_nodes_from_documents(train_doc_list)
        # validation_nodes = parser.get_nodes_from_documents(validation_doc_list)
        sample_text = "Warren Buffet prefers common stock over preferred stock"
        test1 = llm(sample_text)
        test1.open_llm()
        # qwen2 = llm(validation_doc_list[32:64])
        # qwen3 = llm(validation_doc_list[64:96])
        # qwen4 = llm(validation_doc_list[96:128])
        # qwen5 = llm(validation_doc_list[128:160])
        # qwen6 = llm(validation_doc_list[160:192])
        # qwen7 = llm(validation_doc_list[192:224])
        # qwen8 = llm(validation_doc_list[224:256])
        # p1 = Process(target=qwen1.llm)
        # p2 = Process(target=qwen2.llm)
        # p3 = Process(target=qwen3.llm)
        # p4 = Process(target=qwen4.llm)
        # p5 = Process(target=qwen5.llm)
        # p6 = Process(target=qwen6.llm)
        # p7 = Process(target=qwen7.llm)
        # p8 = Process(target=qwen8.llm)
        # p1.start()
        # p2.start()
        # p3.start()
        # p4.start()
        # p5.start()
        # p6.start()
        # p7.start()
        # p8.start()
        # p1.join()
        # p2.join()
        # p3.join()
        # p4.join()
        # p5.join()
        # p6.join()
        # p7.join()
        # p8.join()


        
        
        
        
        
        
        
        
        
        # train_nodes, validation_nodes = self.create_nodes()   
        # for i, node in enumerate(train_nodes):
        #     print(f"Node {i} text: {node.text[:100]}...")
        #     if not node.text.strip():
        #         print(f"Empty node text at index {i}") 
        # llm = HuggingFaceInferenceAPI(
        #     model_name="Qwen/Qwen3-8B",
        #     token=os.getenv("HF_TOKEN"),
        #     provider="auto",  # this will use the best provider available
        # )
       
        # qa_generate_prompt_tmpl = """\
        # Context information is below.
        # ---------------------
        # {context_str}
        # ---------------------
        # Generate {num_questions_per_chunk} question(s) based on the context. Each question must:
        # - Be clear, specific, and directly answerable using only the provided context.
        # - Avoid statements, lists, or answers; only provide the question.
        # - Be relevant to financial analysis, investment decisions, or business operations, as the context comes from financial documents (e.g., SEC filings).
        # Example: If the context mentions revenue, ask about revenue specifics, not unrelated topics.
        # """

        # # validation_dataset = generate_question_context_pairs(
        # #     validation_nodes,
        # #     llm=llm,
        # #     num_questions_per_chunk=1,
        # #     qa_generate_prompt_tmpl=qa_generate_prompt_tmpl,
        # # )
        # # validation_dataset.save_json("validation_dataset.jsonl")
        # # print("successfully created validation dataset!")    

    
        # training_dataset = generate_question_context_pairs(
        #     train_nodes[:100],
        #     llm=llm,
        #     num_questions_per_chunk=1,
        #     qa_generate_prompt_tmpl=qa_generate_prompt_tmpl,
        # )

        # training_dataset.save_json("train_dataset.jsonl")
        # print("successfully created training dataset!")


                


