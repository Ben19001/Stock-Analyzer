#want this to be a class in python with 
    #methods:
#pass in query
#see if there's a stock in the query
# if yes, find CIK #       
#what is the sec.gov / EDGAR db CIK # for walmart stock, excluding the trialing 0s
#call it in url
#use selenium to download file in current directory
#store it in vector db and delete that file, then search
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from google import genai
import os
from langchain_core.documents import Document
from pathlib import Path
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
import pandas as pd
from sentence_transformers import SentenceTransformer
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
from bs4 import BeautifulSoup
from dcf import dcf
from tgr import tgr
import threading
import queue #need this because return values are not passed to main thread
import requests
from huggingface_hub import InferenceClient
load_dotenv()


#other considerations: need a way to detect duplicates in collection -> do it after we downloaded the file and embedded it. If one already exists then don't do it

class secWeb:
    def __init__(self, collection, query, embedding_model):
        self.collection = collection
        self.embedding_model = embedding_model
        self.query = query
        self.driver = webdriver.Chrome()  # or any other driver you're using

    def embedding_function(self, text: str) -> list[float]:
        if not text.strip():
            print("Attempted to get embedding for empty text.")
            return []

        embedding = self.embedding_model.encode(text)

        return embedding.tolist()

    def storeFile(self):
        raw_pdf_path = Path("./Downloads")
        all_splits = []
        for file in raw_pdf_path.iterdir():
            raw_text = PyPDFLoader(file).load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
            splits = text_splitter.split_documents(raw_text)
            all_splits.extend(splits)
        records = []
        for split in all_splits:
            embedding = self.embedding_function(split.page_content)
            searchQuery = [
                {
                    "$vectorSearch": {
                        "index": "vector_index",
                        "queryVector": embedding,
                        "path": "embedding",
                        "limit": 1,
                        "exact": True
                    }
                }
            ]
            # results = list(self.collection.aggregate(searchQuery))
            # if results:
            #     continue
            records.append({
                "text": split.page_content,
                "embedding": embedding
            })

        dataset_df = pd.DataFrame(records)
        self.collection.insert_many(dataset_df.to_dict("records"))
        print("vector store successfully created in sec-web " + str(len(all_splits)))
        print(f"Total splits: {len(all_splits)}")
        print(f"Unique splits to insert: {len(records)}")

        #remove files
        for file in raw_pdf_path.iterdir():
            file.unlink()
            
        
    
    def downloadFile(self, company):
        # client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        # pdf_url_fetched = client.models.generate_content(
        #     model="gemini-2.5-flash", contents=f"give me a link where i can download the most recent 10k report as a pdf from the {company} website. Please provide the link only, where the pdf is already given to me. I don't need to click on anything else, I'm already there"

        # )


        # url = "https://corporate.target.com/getmedia/c23bca62-1790-47bd-ad0e-6971aee4f78d/2024-Annual-Report-Target-Corporation.pdf"#pdf_url_fetched.text
        # print(f"URL from gemini: {url}")
        # #f"https://www.sec.gov/edgar/browse/?CIK={cik}&owner=exclude"
        # chromedriver_path = Path("/Users/benkupersmit/Downloads/chromedriver-mac-arm64/chromedriver")
        # download_dir = os.path.join(os.getcwd(), "Downloads")
        # chrome_options = Options()
        # chrome_options.add_argument(f"--headless")  # Runs Chrome in headless mode (without UI)
        # chrome_options.add_argument(f"--no-sandbox")  # Disable sandbox mode (needed for some systems)
        # chrome_options.add_argument(f"--disable-dev-shm-usage")
        # chrome_options.add_experimental_option("prefs", {
        #     "download.default_directory": download_dir,  # Set download directory
        #     "download.prompt_for_download": False,  # Don't ask for download location
        #     "safebrowsing.enabled": True  # Enable safe browsing
        # })
        # service = Service(executable_path=chromedriver_path)
        # driver = webdriver.Chrome(service=service)  
        # driver.get(url)
        # # download_button = driver.find_element(By.XPATH, '//*[@id="download-original"]')
        # # download_button.click()

        # save_path = os.path.join(os.getcwd(), "Downloads", f"{company}.pdf")
        # headers = {
        #     "User-Agent": "MyResearchBot/1.0 (ben.kupersmit@example.com)",
        # }
        # response = requests.get(url, headers=headers)
        # if response.status_code == 200:
        #     with open(save_path, 'wb') as f:
        #         f.write(response.content)
        #     print(f"Downloaded to {save_path}")
        # else:
        #     print(f"Failed to download: {response.status_code}")


        # # WebDriverWait(driver, 10).until(
        # #     EC.element_to_be_clickable((By.XPATH, '//*[@id="filingsStart"]/div[2]/div[3]/h5/a'))
        # # )

        # # document = driver.find_element(By.XPATH, '//*[@id="filingsStart"]/div[2]/div[3]/h5/a')
        # # document.click()


        # # WebDriverWait(driver, 10).until(
        # #     EC.element_to_be_clickable((By.XPATH, '//*[@id="selected-filings-annualOrQuarterly"]/ul/li[2]/a[1]'))
        # # )
        # # secondDocument = driver.find_element(By.XPATH, '//*[@id="selected-filings-annualOrQuarterly"]/ul/li[2]/a[1]')
        # # secondDocument.click()

       
        # # url_two = secondDocument.get_attribute("href")
        # # headers = {
        # #     "User-Agent": "MyResearchBot/1.0 (ben.kupersmit@example.com)",
        # # }

        # # response = requests.get(url_two, headers=headers)
        # # soup = BeautifulSoup(response.content, "html.parser")
        # # print(soup.prettify())
        
        # driver.quit()
       


        self.storeFile()


    def prepareForDCF(self, ticker):
        tgr_instance = tgr(ticker)
        tax_rate_set = tgr_instance.find_tax_rate()
        tax_rate_averaged= sum(tax_rate_set.values()) / len(tax_rate_set)
        tgr_calculation = tgr_instance.calculate_tgr()
        dcf_instance = dcf(ticker, tgr_calculation, tax_rate_averaged)
        margin_of_safety = dcf_instance.calculateMarginOfSafety()
        #need to find a way to inject this into the context:
        return margin_of_safety



    
    def verifyStock(self) -> float | bool:
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=f"Does the following query contain or reference a stock? If yes, please just name the stock, and if not just say No: {self.query}"
        )
        print(response.text)
        if(response.text=="No" or response.text=="No."):
            return False
        else:
            secondResponse = client.models.generate_content(
                model="gemini-2.5-flash", contents=f"Provide the exact CIK number for the company named '{response.text}' from the SEC EDGAR database, excluding any leading or trailing zeros. Just give me the number."

            )
            print(f"CIK: {secondResponse.text}")
            
            downloadThread = threading.Thread(target=self.downloadFile, args=(response.text,))
            downloadThread.start()


            tickerFetch = client.models.generate_content(
                model="gemini-2.5-flash", contents=f"Provide just the ticker symbol for the company named '{response.text}', and that ticker only"

            )
            print(f"Ticker: {tickerFetch.text}")
            dcf_result_queue = queue.Queue() #creates a queue
            ticker = tickerFetch.text
            def dcf_wrapper(ticker):
                result = self.prepareForDCF(ticker)
                dcf_result_queue.put(result)
            
            dcfThread = threading.Thread(target=dcf_wrapper, args=(ticker,))
            dcfThread.start()

            downloadThread.join()
            dcfThread.join()

            margin_of_safety = dcf_result_queue.get()
            return margin_of_safety
            
           

            #//*[@id="content"]/div[2]/div[2]/div/div/div[1]/div/section[1]/div/div[2]/div[2]/div[2]/div/table/tbody/tr[13]/td[5]
            #return secondResponse.text
    





        


        
