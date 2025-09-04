import os #for environment variables
from openai import OpenAI
from dotenv import load_dotenv
import json
from pypdf import PdfReader
import cohere
from llama_index.core import Document
from llama_index.llms.google_genai import GoogleGenAI

#from langchain.schema import Document   # not from llama_index.core

from google import genai
from pathlib import Path   
from langchain.text_splitter import RecursiveCharacterTextSplitter
from llama_index.core.node_parser import LangchainNodeParser
from llama_index.finetuning import generate_cohere_reranker_finetuning_dataset
from llama_index.postprocessor.cohere_rerank import CohereRerank

from llama_index.finetuning import CohereRerankerFinetuneEngine
from llama_index.core.evaluation import EmbeddingQAFinetuneDataset
from llama_index.core.node_parser import SentenceSplitter

from langchain_community.document_loaders import PyPDFLoader
import pandas as pd
from sentence_transformers import SentenceTransformer
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
from llama_index.core.evaluation import generate_question_context_pairs
import certifi
from huggingface_hub import InferenceClient
from transformers import AutoTokenizer
import threading
from llama_index.llms.cohere import Cohere
from sec_web import secWeb
from finetuning import finetuning




load_dotenv()
embedding_model = SentenceTransformer("BAAI/bge-large-en-v1.5")


uri = os.getenv("MONGODB_URI")
client = MongoClient(uri, tlsCAFile=certifi.where(),server_api=ServerApi("1"))
db = client["wbchatbot"]
collection = db["wbchatbot_docs"]
#collection.delete_many({})

# try:
#     collection = db.get_collection(collection_name)
# except Exception as e:
#     print(f"Collection '{collection_name}' not found, creating...")
#     collection_definition = CollectionDefinition(
#         vector=CollectionVectorOptions(
#             dimension=384,   # MiniLM-L6-v2 outputs 384-dim vectors
#             metric=VectorMetric.COSINE
#         )
#     )
#     collection = db.create_collection(
#         collection_name,
#         definition=collection_definition
#     )
# collection_definition = CollectionDefinition(
#     vector=CollectionVectorOptions(
#         dimension=384,   # MiniLM-L6-v2 outputs 384-dim vectors
#         metric=VectorMetric.COSINE
#     )
# )
# collection = db.create_collection(
#     collection_name,
#     definition=collection_definition
# )
# print("Collections now:", db.list_collection_names())


#print(os.getenv("LANGCHAIN_API_KEY"))  # should print "true"
#hf_token = os.environ.get("HF_TOKEN")

# def validateAPI():
#     openai.api_key = os.getenv("OPENAI_API_KEY")
#     print(openai.models.list())  # Should return available models
# validateAPI()
# def testHF():
#     client = OpenAI(
#         base_url="https://router.huggingface.co/v1",
#         api_key=os.getenv("HF_TOKEN"),
#     )
#     completion = client.chat.completions.create(
#         model="moonshotai/Kimi-K2-Instruct",
#         messages=[
#             {
#                 "role": "user",
#                 "content": "Who was the first American president?"
#             }
#         ],
#     )

#     print(completion.choices[0].message)

#testHF()


def get_embedding(text: str) -> list[float]:
    if not text.strip():
        print("Attempted to get embedding for empty text.")
        return []

    embedding = embedding_model.encode(text)

    return embedding.tolist()


# def index_pdfs():
#     raw_pdf_path = Path("./shm1.pdf") #./WBChatbot/data/raw_pdfs
#     all_splits = []
#     #
#     #for file in raw_pdf_path.iterdir():
#         # raw_text = PyPDFLoader(file).load()
#         # text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
#         # splits = text_splitter.split_documents(raw_text)
#         # all_splits.extend(splits)
#     raw_text = PyPDFLoader(raw_pdf_path).load()
#     text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
#     splits = text_splitter.split_documents(raw_text)
#     all_splits.extend(splits)

#     records = []
#     for split in all_splits:
#         embedding = get_embedding(split.page_content)
#         records.append({
#             "text": split.page_content,
#             "embedding": embedding
#         })

#     dataset_df = pd.DataFrame(records)
#     collection.insert_many(dataset_df.to_dict("records"))
#     print("vector store successfully created " + str(len(all_splits)))
#     #print(vectorstore)
#     # collection = db.create_collection(
#     #     "wbchatbot_docs",
#     #     dimension=384,   # MiniLM-L6-v2 embedding size
#     #     metric="cosine"
#     # )
#     acceptInput()

def convert_to_jsonl():
    json_directory = Path("./cohere_datasets")   

    for json_file in json_directory.iterdir():
        if json_file.suffix == ".json":  # only process .json files
            with open(json_file, "r") as f:
                data = json.load(f)  # load the JSON

            # If the JSON is a list of objects
            output_file = json_file.with_suffix(".jsonl")
            with open(output_file, "w") as out_f:
                for record in data:
                    out_f.write(json.dumps(record) + "\n")

            print(f"Converted {json_file} → {output_file}")

            



#switch to mongodb instead of astra db
def acceptInput():
    while True:
        query = input("Enter your query (or type 'exit' to quit): ")
        if query.lower() == "exit":
            break
        if not query.strip():
            print("Please enter a valid query.")
            continue
        context = ""  # Initialize context as an empty string
        ft = finetuning(collection, query, embedding_model)
        ft.create_datasets()
        sec_web = secWeb(collection, query, embedding_model)
        additional_context = sec_web.verifyStock()
        print(f"Additional context: {additional_context}")
        if isinstance(additional_context, float):
            additional_context = additional_context / 100
            context += f"Margin of Safety from DCF: {additional_context:.2%}\n"
        elif isinstance(additional_context, bool):
            context += "No additional context available.\n"

        # scrapeWebAndDownloadFiles = threading.Thread(target=sec_web.verifyStock)
        # scrapeWebAndDownloadFiles.start()
        kv = get_embedding(query)
        pipeline = [
            {
                "$vectorSearch": {
                    "index": "vector_index",
                    "queryVector": kv,
                    "path": "embedding",
                    "numCandidates": 500,  # Number of candidate matches to consider
                    "limit": 50,  # Return top 4 matches
                }
            },
            {
               "$project": {
                "_id": 0,
                "text": 1,   # Include the actual text
                "score": {"$meta": "vectorSearchScore"}  # Include similarity score
                }
            },
        ]
        results = collection.aggregate(pipeline)
        co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))
        documents=list(map(lambda x:x["text"], results))
        #documents=[result.get('text') for result in results]
        reranked_results = co.rerank(query=query, documents=documents, top_n=5, model='rerank-v3.5') #uses cohere's reranking to pick most 5 similar
        #print(f"Reranked results: {reranked_results}")

        #print(reranked_results.results[0].index)
        index_list = []
        for result in reranked_results.results:
            index_list.append(result.index)
          
        parser = SentenceSplitter()
        num_questions_per_chunk = 1
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=f"Which sources should i check if i want to know the following? Just provide the list of documents: {query}"
        )
    
        llm = GoogleGenAI(
            model="gemini-2.5-flash",
            api_key=os.getenv("GEMINI_API_KEY"),
            # api_key="some key",  # uses GOOGLE_API_KEY env var by default
        )   
        a_generate_prompt_tmpl = f"Please prioritize these list of sources for your reranking.\n\nContext information is below.\n\n---------------------\n{response.text}\n---------------------"
        for index in index_list:
            result = collection.find().skip(index).limit(1)
            for doc in result:
               text = doc["text"]
               print(text)
               context += text
               langchain_doc = Document(page_content=text)
               # Parse into nodes
               nodes = parser.get_nodes_from_documents([langchain_doc])
               print(f"Got {len(nodes)} nodes from doc at index {index}")
               # create dataset
            file_path=f"./cohere_datasets/val_dataset_{index}.jsonl"
            rerank_dataset = co.datasets.create(
                name="rerank-dataset",
                data=open(file_path, "rb"),
                type="reranker-finetune-input",
            )
            print(co.wait(rerank_dataset))

            # start the fine-tune job using this dataset
            finetune = co.finetuning.create_finetuned_model(
                request=FinetunedModel(
                    name="rerank-ft",
                    settings=Settings(
                        base_model=BaseModel(
                            name="english",
                            base_type="BASE_TYPE_RERANK",
                        ),
                        dataset_id=my - rerank_dataset.id,
                    ),
                )
            )

            print(
                f"fine-tune ID: {finetune.id}, fine-tune status: {finetune.status}"
            )

            #    training_dataset = generate_question_context_pairs(
            #         nodes,
            #         llm=llm,
            #         num_questions_per_chunk=num_questions_per_chunk,
            #         qa_generate_prompt_tmpl=a_generate_prompt_tmpl,
            #     )

            #    dataset_name = f"val_dataset_{index}.json"
            #    generate_cohere_reranker_finetuning_dataset(
            #      training_dataset, 
            #      finetune_dataset_file_name=dataset_name,
            #      num_negatives=5,
            #      hard_negatives_gen_method="random",
            #      embed_model=embedding_model,
            #     )

            #    train_file_name = f"val_dataset_{index}.jsonl"
               
            #    finetune_model_random_hard_negatives = CohereRerankerFinetuneEngine(
            #         train_file_name=train_file_name,
            #         # val_file_name=val_file_nam,
            #         model_name="document_reranker_5_random_hard_negatives",
            #         model_type="RERANK",
            #         base_model="english",
            #     )
            #    finetune_model_random_hard_negatives.finetune()
            #    #    training_dataset.save_json(f"val_dataset_{index}.json")
            #    print(f"training dataset saved for index {index}")
            
            # Append each result's text and score to context
            #context += f"Text: {result.get('text', 'N/A')}\nScore: {result.get('score', 'N/A')}\n\n"
        
       

        if not context:
            print("No relevant documents found.")
            continue
        
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

        # Example: count tokens in your context
        context_token_count = len(tokenizer.encode(context))
        print(f"Total tokens in context: {context_token_count}")
        
        # Feed context to LLM
        llmClient = InferenceClient(token=os.getenv("HF_TOKEN"))
        completion = llmClient.chat.completions.create(
            model="Qwen/Qwen3-8B",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Warren Buffett."
                        "Cite specific financial data, risks, and business details from the context first, "
                        "then add Buffett-style insights only to interpret that data. "
                        "If a company is mentioned in the query, evaluate the investing criteria of that company based on the context."
                        "If a margin of safety from DCF is provided, use it to support your answer."
                        "Make your response a max of 10,000 tokens."
                    )
                },
                {
                    "role": "user",
                    "content": f"Context: {context}\n\nQuery: {query}"
                }
            ],
            max_tokens=10000, #max token in response
            temperature=0.7 #controls randomness of output, 0 is deterministic, 1 is random
        )
        print(completion.choices[0].message.content)
        #put results into LLM context

      
    

acceptInput()
#index_pdfs()

