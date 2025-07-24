from dotenv import load_dotenv
from service.generateContent import generateContent
load_dotenv()
from PIL import Image
from service.client import init_client

# iniciar cliente de vertex (Nueva función)
client = init_client()
model = "gemini-2.5-flash"
image = Image.open("imagen_generada.png")


#client.models.generate_content_stream( 

# GUARDAR ENBEDINGS , VECTOR SEARCH (DEMO)

#Embeddings -> encode data
#vercor search_> index and search data

#https://www.youtube.com/watch?v=YlAWtEAJl9g
#https://cloud.google.com/vertex-ai/generative-ai/docs/rag-engine/rag-quickstart?hl=es-419

# pregunta concreta , sin contexto  (generada a traves de una funcion personalizada)
res = generateContent(
    prompt="¿explicame sobre la cultura inca de forma resumida ?",
    model="gemini-2.5-pro",
    client=client,
    system_instruction="Eres un asistente conversacional amigable.",
   
)

print("Respuesta: "+ res)


print("Bienvenido a la demo conversacional de vertex.")

chat = client.chats.create(model="gemini-2.5-flash" )
exitConversation = False
# Iniciar una conversación

while not exitConversation:

    action = input("Elige una opción:  1. Chatear -- 2. Nueva conversación  -- 3. Salir  : ")
    
    try:
        action= float(action)
    except ValueError:
        print("Por favor, ingresa un número válido.")
        continue

    if action == 1:
        input_text = input("(Tú): ")
        response = chat.send_message(input_text)
        print(("Chatbot: ")+response.text)
    elif action == 2:
        chat = client.chats.create(model="gemini-2.5-flash" )
        print("Nueva conversación iniciada.")
    elif action == 3:
        exitConversation = True
        print("Saliendo de la conversación...")
    else:
        print("Opción no válida.")


# resumen de la conversacion
# for message in chat.get_history():
#     print(f'role - {message.role}',end=": ")
#     print(message.parts[0].text)


# # tools o herramientas de busqueda de google
from google.genai.types import Tool, GenerateContentConfig, GoogleSearch


google_search_tool = Tool(
    google_search = GoogleSearch()
)
response = client.models.generate_content(
    model=model,
    contents="Cuanto cuesta a hoy la accion de NVIDIA?",
    config=GenerateContentConfig(
        tools=[google_search_tool],
        response_modalities=["TEXT"],
    )
)

print(response.text)


from vertexai.preview.vision_models import ImageGenerationModel


# generacion de imagenes

imagen_model = ImageGenerationModel.from_pretrained("imagen-3.0-generate-002")

# # Example 1 image
response = imagen_model.generate_images(
    prompt="Neon lights in the dark street with the words 'Suscribete al canal', cinematic style, cyberpunk style",
    number_of_images=1,          # Número de imágenes a generar (por defecto suele ser 1, puedes poner hasta 4 o más si el modelo lo permite)
    aspect_ratio="16:9",         # Relación de aspecto, puede ser "1:1", "16:9", "4:3", etc.
   
)

with open("imagen_generada.png", "wb") as f:
    f.write(response.images[0]._image_bytes)
    
    
img = Image.open("imagen_generada.png")
img.show() 
    
    
    
# # Example 2    
# response = imagen_model.generate_images(
# prompt='A macro photograph of a colorful tiny gnome riding a snail through a thick green forest, magical, fantasy',
# number_of_images=2,
# aspect_ratio="1:1"
# )



# with open("imagen_generada2.png", "wb") as f:
#     f.write(response.images[0]._image_bytes)
    
    
# img = Image.open("imagen_generada2.png")
# img.show() 
    
    