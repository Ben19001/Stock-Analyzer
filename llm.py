from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import pipeline
import torch
import os
from google import genai
from dotenv import load_dotenv




class llm:
    def __init__(self, text_chunk):
        self.text_chunk = text_chunk
        load_dotenv()
            
    #for open models
    def open_llm(self):
        model_name = "Qwen/Qwen3-4B-Thinking-2507"

        # load the tokenizer and the model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )

        # prepare the model input
        sample_line = '{"query": "What are your views on the supreme court\'s decision to make playing national anthem mandatory in cinema halls?", "relevant_passages": ["What are your views on Supreme Court decision of must National Anthem before movies?"], "hard_negatives": ["Is the decision of SC justified by not allowing national anthem inside courts but making it compulsory at cinema halls?", "Why has the supreme court of India ordered that cinemas play the national anthem before the screening of all movies? Is it justified?", "Is it a good decision by SC to play National Anthem in the theater before screening movie?", "Why is the national anthem being played in theaters?", "What does Balaji Vishwanathan think about the compulsory national anthem rule?"]}'
        prompt = f"Based on this chunk of text: {self.text_chunk}, generate a line of jsonl that is formated like this for my cohere training dataset: \n {sample_line}"
        messages = [
            {"role": "user", "content": prompt},
        ]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        # conduct text completion
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=32768
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

        print("thinking content:", thinking_content)
        print("content:", content)

        
        

       
    


        


    #for closed models
    def llm(self):
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        sample_line = '{"query": "What are your views on the supreme court\'s decision to make playing national anthem mandatory in cinema halls?", "relevant_passages": ["What are your views on Supreme Court decision of must National Anthem before movies?"], "hard_negatives": ["Is the decision of SC justified by not allowing national anthem inside courts but making it compulsory at cinema halls?", "Why has the supreme court of India ordered that cinemas play the national anthem before the screening of all movies? Is it justified?", "Is it a good decision by SC to play National Anthem in the theater before screening movie?", "Why is the national anthem being played in theaters?", "What does Balaji Vishwanathan think about the compulsory national anthem rule?"]}'
        prompt = f"Based on this chunk of text: {self.text_chunk}, generate a line of jsonl that is formated like this for my cohere training dataset: \n {sample_line}"
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt
        )
        with open("training_dataset.jsonl", "a") as f:
            f.write(response.text + "\n")


        #for text_chunk in self.text_chunk_array:
             # prepare the model input
            
       
    
    



