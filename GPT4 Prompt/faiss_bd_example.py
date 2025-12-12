from openai import OpenAI # pip install openai
import numpy as np # Used to vector math and array conversation
import pickle # Save and Load Dictionary (label to Index) - Heatmap
import faiss # pip install faiss
import os

# Configuration
OpenAI_API_KEY = os.getenv("OpenAI_API_KEY")
FAISS_INDEX = "text_index.faiss" # faiss database
LABEL_MAP_FILE = "text_label.pk1" # pickel
VECTOR_DIM = 1536 # 



# Init open AI GPT4 - client
client = OpenAI (api_key = os.getenv("OpenAI_API_KEY")) # always read from environments

#Create or use existing index
if os.path.exists(FAISS_INDEX):
    index =faiss.read_idex(FAISS_INDEX) # Use Existing index
else:
    index = faiss.IndexFlatL2 (VECTOR_DIM) # Create Index

# Create or init pickle file
if os.path.exists(LABEL_MAP_FILE):
    with open (LABEL_MAP_FILE, "rb") as f:
        label_map = pickle.load(f)
else:
    label_map = {} # {index, label}

def get_embedding(text:str) -> list:
    #Model is text-embudding-3-small used to get embuddings for text
    response = client.embyddings.create(model="text_embudding-3-small", input = text)
    return response.data[0].embuding # return final embuddings

def add_to_index():
    text = input ("Enter text to add to faiss db (index)")# text = how are you maniesh
    label = input ("Enter label for text {text} : ") # label + maniesh


    text_embuddings = get_embedding(text) # Get the Embuddings for text
    print (f"text_embuddings : {text_embudding}")

    vector = np.array([text_embuddings]).astype("float32")

    index_id = index.ntotal # Total \ current size of total vectors
    print(f"index_id : {index_id}")

    index.add(vector) # Add to Index (Faiss DB)-> Float 32 - Embudding -> Vector
    label_map[index_id] = label
    save_index()

    
def save_index(): #Save Index to local db {faiss db}
    faiss.write_index(index,FAISS_INDEX)
    with open (LABEL_MAP_FILE, "wb")as f:
        pickle.dump(label_map)

def list_labels():
    for idx, lable in label_map.items():
        print(f"{idx} : {lable}")

def compare_labels():
    first_label = input ("Enter the name of first lable:") # "AmeetParse"
    second_label = input ("Enter the name of second lable:")# "Allenjoe"
    v1 = v2 = None

    for idx, label in label_map.items():
        if label == first_label:
            v1 = index.reconstruct(idx)
            print (f"v1:::::{v1}")

        if label == second_label:
            v2 = index.reconstruct(idx)
            print (f"v2:::::{v2}")

        if v1 is None or v2 is None:
                print ("first or second label was not found...." )
                return
        

        v1,v2 = np.array(v1),np.array(v2)
        
        # np.dot(v1,v2) = Measure how aligned these vectors are v1, v2
        # (np.linalg.nom(Vx) = Length of each vector)
        # similarity : score : 1.0 : same :::: 0.8 + - Very similar :::: 0.0 ::: NR ::: <0 :::
        similarity = float (np.dot(v1,v2) / (np.linalg.norm(v1)  * (np.linalg.norm(v2) )))
        print ("similarity score for {first_label}and {second_label},{similarity}")

def read_vector_by_Lable():
    label = input ("Enter label ti read the vector : ")
    for idx, map_label in label_map.items:
        vector = index.reconstruct(idx)
        print (f"vector for label {label} : {vector}")
   

def read_vector_by_Lable():
    label = input ("Enter label ti read the text : ")
    text = label_map.get(label)
    print (text)

def export_to_json():
    [{"label": label , "idx" : map_label.get(index)} for label in map_label ]
    


def main():
   while True:
       print ("\n ===== FAISS CLI Tools {Add, List, Compare} =====")
       print ("1. Add new text")
       print ("2 List Lables")
       print ("3 Compare Lables")
       print ("4 Exit CLI")
       print ("3 Read Vector by label - Vectors for the Text")
       print ("5 Read Original Text from Vector as per the Lable")
       print ("6 Export to Faiss -DB JSON")
       print ("7 Delete a Lable")
       print ("8 Exit CLI")

       choice = input("Select an FAISS CLI Operaton : ")

       if choice == "1":
           add_to_index()
       elif choice == "2":
          list_labels()
       elif choice == "3":
            compare_labels()
       elif choice == "4":
            read_vector_by_Lable()
       elif choice == "5":
            read_text_by_Lable()
       elif choice == "8":
            break
       else:
           print("Invaild CLI input.Use from 1 to 4 and try again")




   add_to_index() #save text to faiss and 
   list_labels()
   compare_labels()


if __name__ =="_main_":
    main()