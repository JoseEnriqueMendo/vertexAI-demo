import os
import json
import requests
import vertexai
from datetime import datetime
from vertexai.language_models import TextEmbeddingModel
from google.oauth2 import service_account
from google.auth.transport.requests import Request
from google.cloud import aiplatform, storage
from google.cloud import aiplatform_v1
from vertexai import rag
from vertexai.generative_models import GenerativeModel, Tool
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
# Configuración
JSON_KEY_PATH = os.getenv("PATH_KEYS_BANK")
PROYECT_ID =os.getenv("ID_PROYECT")
LOCATION = os.getenv("LOCATION")
INDEX_DISPLAY_NAME = "test"  # Nombre del indice 
ENDPOINT_DISPLAY_NAME = "test_endpoint" # nombre del endpoint
LOCAL_FILE = "embeddings.json"
BUCKET_NAME = "test_data_132"
GCS_DIR = f"gs://{BUCKET_NAME}/embeddings_data/" 
GCS_FILE = f"{GCS_DIR}embeddings.json"
API_KEY_GEMINI=os.getenv("API_KEY_GEMINI")
#CONFIG
DIMENSIONS = 768 #  Número de dimensiones del vector
APPROXIMATE_NEIGHBORS_COUNT = 150                 #  Vecinos aproximados por consulta
DISTANCE_MEASURE_TYPE = "DOT_PRODUCT_DISTANCE"    #  Tipo de métrica de distancia
LEAF_NODE_EMBEDDING_COUNT = 1000                  #  Vectores por nodo hoja
LEAF_NODES_TO_SEARCH_PERCENT = 7                   # Porcentaje de nodos hoja a buscar
ADD_NEW_EMBEDDINGS=False
TEST_RAG=False
NAME_FILE_RAG = "test_corpus"
PATH_FILE_RAG="test_data_132/text_data/"

#AUX VARIABLES
index_response=None
existing_endpoint = None

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = JSON_KEY_PATH

client = aiplatform_v1.IndexServiceClient(
    client_options={"api_endpoint": f"{LOCATION}-aiplatform.googleapis.com"}
)

parent = f"projects/{PROYECT_ID}/locations/{LOCATION}"

##########################################################################################################
# Verificar si ya existe
existing_index = None
print("Buscando índices existentes...")
for idx in client.list_indexes(parent=parent):
    if idx.display_name == INDEX_DISPLAY_NAME:
        existing_index = idx
        break

if existing_index:
    print(f"🟢​ El índice '{INDEX_DISPLAY_NAME}' ya existe:")
    print(f"🟢​ Resource index name: {existing_index.name}")
    index_response=existing_index
else:
    print(f"🚀 Creando nuevo índice '{INDEX_DISPLAY_NAME}'...")

    index = aiplatform_v1.Index(
        display_name=INDEX_DISPLAY_NAME,
        metadata_schema_uri="gs://google-cloud-aiplatform/schema/matchingengine/metadata_schema_1.0.0.yaml", # predefinido por vertex ai
        mmetadata={
        "config": {
            "dimensions": DIMENSIONS,
            "approximateNeighborsCount": APPROXIMATE_NEIGHBORS_COUNT,
            "distanceMeasureType": DISTANCE_MEASURE_TYPE,
            "algorithmConfig": {
                "treeAhConfig": {
                    "leafNodeEmbeddingCount": LEAF_NODE_EMBEDDING_COUNT,
                    "leafNodesToSearchPercent": LEAF_NODES_TO_SEARCH_PERCENT
                }
                    }
            }
        }
    )

    operation = client.create_index(parent=parent, index=index)
    print("🟢 Esperando a que el índice se cree (esto puede tardar unos minutos)...")
    index_response = operation.result()
    print("🟢 Índice creado:")
    print(f"   Resource name: {index_response.name}")




# my_index_id = "[your-index-id]"
# my_index = aiplatform.MatchingEngineIndex(my_index_id)

# my_index_endpoint_id = "[your-index-endpoint-id]"
# my_index_endpoint = aiplatform.MatchingEngineIndexEndpoint(my_index_endpoint_id)


##########################################################################################################

# variable unica que sirve para la creacion del endpoint si no existiera
UID = datetime.now().strftime("%m%d%H%M")

index_endpoint_client = aiplatform_v1.IndexEndpointServiceClient(
    client_options={"api_endpoint": f"{LOCATION}-aiplatform.googleapis.com"}
)


for ep in index_endpoint_client.list_index_endpoints(parent=parent):
    if ep.display_name == ENDPOINT_DISPLAY_NAME:
        existing_endpoint = ep
        break

# Crear endpoint si no existe
if existing_endpoint:
    print(f"🟢 El endpoint '{ENDPOINT_DISPLAY_NAME}' ya existe:")
    print(f"Resource Endpoint {existing_endpoint.name}")
    endpoint_name = existing_endpoint.name
else:
    print(f"🚀 Creando nuevo endpoint '{ENDPOINT_DISPLAY_NAME}'...")
    index_endpoint = aiplatform_v1.IndexEndpoint(display_name=ENDPOINT_DISPLAY_NAME)
    operation = index_endpoint_client.create_index_endpoint(parent=parent, index_endpoint=index_endpoint)
    index_endpoint = operation.result()
    endpoint_name = index_endpoint.name
    print(f"🟢 Endpoint creado: {endpoint_name}")

    # Verificar si el índice ya está desplegado
    deployed = False
    endpoint = index_endpoint_client.get_index_endpoint(name=endpoint_name)
    for deployed_index in endpoint.deployed_indexes:
        if deployed_index.index == index_response.name:  # o existing_index.name si ya existía
            deployed = True
            print(f"🟢 El índice ya está desplegado en el endpoint:")
            print(f"   Deployed Index ID: {deployed_index.id}")
            print(f"   Index: {deployed_index.index}")
            break

    # Desplegar si no lo está
    if not deployed:
        print("🚀 Desplegando el índice en el endpoint...")

        deploy_request = aiplatform_v1.DeployIndexRequest(
            index_endpoint=endpoint_name,
            deployed_index=aiplatform_v1.DeployedIndex(
                id= f"embvs_tutorial_deployed_{UID}",  
                index=index_response.name if not existing_index else existing_index.name,
            
            )
        )

        deploy_operation = index_endpoint_client.deploy_index(request=deploy_request)
        deploy_operation.result()
        print("🟢 Índice desplegado exitosamente.")
    
    
    
# Extraer parametros necesarios
ENDPOINT_ID = endpoint_name.split("/")[-1]
print(f"🟢 ID del endpoint: {ENDPOINT_ID}")   
DEPLOYED_INDEX_ID=existing_endpoint.deployed_indexes[0].id
print(f"🟢 DEPLOYED_INDEX_ID : {DEPLOYED_INDEX_ID}") 
PUBLIC_ENDPOINT_DOMAIN_NAME=existing_endpoint.public_endpoint_domain_name
print(f"🟢 PUBLIC_ENDPOINT_DOMAIN_NAME : {PUBLIC_ENDPOINT_DOMAIN_NAME}") 

##########################################################################################################
if ADD_NEW_EMBEDDINGS:    
    
    # ========== TEXTOS DE ENTRADA ==========
    texts = [
        "Google Cloud Vertex AI is a managed machine learning platform.",
        "On Monday the 20th of 2024 I ate fried fish.",
        "The Simpsons is the best series in the world"
    ]

    # ========== OBTENER EMBEDDINGS ==========
    print("🔍 Obteniendo embeddings con text-embedding-004...")
    model = TextEmbeddingModel.from_pretrained("text-embedding-004")

    items = []
    for i, text in enumerate(texts):
        vector = model.get_embeddings([text])[0].values
        item = {
            "id": f"item-{i+1}",
            "embedding": vector,
            "metadata": {
                "original_text": text
            }
        }
        items.append(item)

    # ========== GUARDAR ARCHIVO LOCAL ==========
    print(f"🟢 Guardando embeddings en '{LOCAL_FILE}'...")
    with open(LOCAL_FILE, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")

    # ========== SUBIR A GOOGLE CLOUD STORAGE ==========
    print("🟢 Subiendo archivo a GCS...")
    storage_client = storage.Client(project=PROYECT_ID)
    bucket = storage_client.bucket(BUCKET_NAME)
    blob = bucket.blob("embeddings_data/embeddings.json")
    blob.upload_from_filename(LOCAL_FILE)
    print(f"🟢 Archivo subido a: {GCS_FILE}")

    # ========== ACTUALIZAR EL ÍNDICE ==========
    print("🟢 Actualizando el índice... (esto puede tardar unos minutos)")
    aiplatform.init(project=PROYECT_ID, location=LOCATION)
    index = aiplatform.MatchingEngineIndex(index_name=existing_index.name)

    operation = index.update_embeddings(
        contents_delta_uri=GCS_DIR,
        is_complete_overwrite=True  # True si deseas reemplazar todo
    )


    print("🟢 Ingesta completada y el índice está actualizado.")
    
  ##########################################################################################################  

if TEST_RAG:

    vertexai.init(project=PROYECT_ID, location=LOCATION)
    
    embedding_model_config = rag.RagEmbeddingModelConfig(
        vertex_prediction_endpoint=rag.VertexPredictionEndpoint(
            publisher_model="publishers/google/models/text-embedding-004"
        )
    )

    rag_corpus = rag.create_corpus(
        display_name=NAME_FILE_RAG,
        backend_config=rag.RagVectorDbConfig(
            rag_embedding_model_config=embedding_model_config
        ),
    )

    paths =  [f"gs://{PATH_FILE_RAG}"]  

    rag.import_files(
        rag_corpus.name,
        paths,
        transformation_config=rag.TransformationConfig(
            chunking_config=rag.ChunkingConfig(
                chunk_size=512,
                chunk_overlap=100,
            )
        ),
        max_embedding_requests_per_min=1000,
    )



    files_pager = rag.list_files(rag_corpus.name)
    files = list(files_pager) 

    if not files:
        print("🟢 El corpus está vacío.")
    else:
        
        print(f"🟢 {len(files)} archivo(s) encontrados en el corpus:")
        for file in files:
            print(f"🟢 Archivo: {file.display_name} |  ID: {file.name}")


    rag_retrieval_config = rag.RagRetrievalConfig(
        top_k=3,  # Recuperar los 3 fragmentos más relevantes (por similitud)
        
        #  Filtro: solo traer resultados con una distancia vectorial menor a 0.5
        filter=rag.Filter(vector_distance_threshold=0.5),
    )


    # response = rag.retrieval_query(
    #     rag_resources=[rag.RagResource(rag_corpus=rag_corpus.name)],
    #     text="¿Cuáles son las mis Ideas futuras según los documentos cargados?",
    #     rag_retrieval_config=rag_retrieval_config,
    # )
    # print(response)

    rag_retrieval_tool = Tool.from_retrieval(
        retrieval=rag.Retrieval(
            source=rag.VertexRagStore(
                rag_resources=[rag.RagResource(rag_corpus=rag_corpus.name)],
                rag_retrieval_config=rag_retrieval_config,
            )
        )
    )

    rag_model = GenerativeModel(
        model_name="gemini-2.5-flash", 
        tools=[rag_retrieval_tool]
    )

    response = rag_model.generate_content(
        "¿Cuáles son las mis Ideas futuras según los documentos cargados?"
    )
    print(response.text)


##########################################################################################################


# modelo nuevo usa models/embedding-001 y genai tambien necesita api key 
#https://aistudio.google.com/app/u/1/apike


genai.configure(api_key=API_KEY_GEMINI)

text = "What did I eat yesterday?"
print("🟢 Obteniendo embedding con modelo embedding-001...")

embedding_response = genai.embed_content(
    model="models/embedding-001",
    content=text,
    task_type="retrieval_document"
)
embedding_values = embedding_response["embedding"]


print("🟢 Conectando con Vertex AI...")
aiplatform.init(project=PROYECT_ID, location=LOCATION)

print("🟢 Conectando al endpoint de índice...")
index_endpoint = aiplatform.MatchingEngineIndexEndpoint(
    index_endpoint_name=f"projects/{PROYECT_ID}/locations/{LOCATION}/indexEndpoints/{ENDPOINT_ID}"
)

print("🟢 Consultando vecinos...")
response = index_endpoint.find_neighbors(
    deployed_index_id=DEPLOYED_INDEX_ID,
    queries=[embedding_values],
    num_neighbors=10,
    return_full_datapoint=True,
)

print("🟢 Resultados:")
for i, neighbor in enumerate(response[0]):
    print(f"\n🔹 Vecino #{i + 1}")
    for key, value in vars(neighbor).items():
        if key != "feature_vector":
            print(f"{key}: {value}")
#################################################################
# modelo antiguo - usa text-embedding-004

# Inicializar Vertex AI
aiplatform.init(project=PROYECT_ID, location=LOCATION)

# Obtener embedding del texto de consulta
text = "What did I eat yesterday?"
print("🟢 Obteniendo embedding del texto...")
model = TextEmbeddingModel.from_pretrained("text-embedding-004")
embedding_values = model.get_embeddings([text])[0].values

# Conectar con el endpoint
index_endpoint = aiplatform.MatchingEngineIndexEndpoint(index_endpoint_name=ENDPOINT_ID)

# Consultar vecinos más cercanos
response = index_endpoint.find_neighbors(
    deployed_index_id=DEPLOYED_INDEX_ID,
    queries=[embedding_values],
    num_neighbors=10,
      return_full_datapoint=True
)
# Mostrar resultados 
print("🟢 Resultados:")
for i, neighbor in enumerate(response[0]):
    print(f"\n🔹 Vecino #{i + 1}")
    for key, value in vars(neighbor).items():
        if key != "feature_vector":
            print(f"{key}: {value}") 

#https://cloud.google.com/vertex-ai/generative-ai/docs/deprecations/genai-vertexai-sdk?hl=es-419

####################################################################

#consulta por api rest


# Ámbito necesario para Vertex AI
SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

# Cargar credenciales
credentials = service_account.Credentials.from_service_account_file(
    JSON_KEY_PATH, scopes=SCOPES
)

# Refrescar token
credentials.refresh(Request())

# Acceso al token
access_token = credentials.token
print("Access Token:", access_token[0:10])


headers = {
    "Authorization": f"Bearer {access_token}",
    "Content-Type": "application/json"
}

url = f"https://{PUBLIC_ENDPOINT_DOMAIN_NAME}/v1/projects/{PROYECT_ID}/locations/{LOCATION}/indexEndpoints/{ENDPOINT_ID}:findNeighbors"

payload = {
    "deployedIndexId": DEPLOYED_INDEX_ID,
    "queries": [
        {
            "datapoint": {
                "featureVector": embedding_values
            }
        }
    ],
    "returnFullDatapoint": True
}

response = requests.post(url, headers=headers, json=payload)
result = response.json()


# Iterar sobre los vecinos más cercanos



with open("resultado_completo.txt", "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

for neighbor_set in result.get("nearestNeighbors", []):
    for neighbor in neighbor_set.get("neighbors", []):
        datapoint = neighbor.get("datapoint", {})
        distance = neighbor.get("distance")

        # Extraer texto desde metadata
        text = datapoint.get("datapointStruct", {}).get("metadata", {}).get("original_text", "Texto no encontrado")

        print(f"🟢 Texto: {text}\n📏 Distancia: {distance}\n{'-'*50}")