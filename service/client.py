import os
from dotenv import load_dotenv
load_dotenv()
from google import genai

def init_client():
    if not os.path.exists(os.getenv("PATH_KEYS_BANK") ):
        raise FileNotFoundError("The key file does not exist. Please check the path.")

    # set up environment variable for Google Application Credentials
    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = os.getenv("PATH_KEYS_BANK") 
    proyectId=os.getenv("ID_PROYECT")
    location=os.getenv("LOCATION")

    client = genai.Client(
        vertexai=True,
        project=proyectId ,    
        location= location,                  
    )

    return client