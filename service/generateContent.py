from google.genai import types

def generateContent(prompt, model, client=None, system_instruction="", image=None, temperature=0.3, max_tokens=65535,  top_p=1.0, seed=1000, candidate_count=1):
    
    if client is None:
        return "Client is not initialized. Please provide a valid client." 

    if not prompt:
        return "Prompt is empty. Please provide a valid prompt."

    if not model:
        return "Model is not specified. Please provide a valid model name."

    try:
            print("... Generating response")
            # Construir contenido correctamente
            contents = [image, prompt] if image else [prompt]

            response = client.models.generate_content(
                model=model,
                contents=contents,  
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,  # Indica al modelo cómo debe comportarse
                    temperature=temperature,       # Controla la creatividad: más bajo = respuestas más predecibles
                   # top_k=top_k,              # Elige entre los 40 tokens más probables en cada paso
                    top_p=top_p,             # Usa solo los tokens cuya suma de probabilidades sea menor a 0.8 (nucleus sampling)
                    seed = seed, # Semilla para la generación aleatoria (0 para desactivar)
                    max_output_tokens= max_tokens, # Limita la cantidad máxima de tokens que puede generar la respuesta
                    # top_k # Detiene la generación si encuentra esta secuencia
                    candidate_count=candidate_count      # Número de respuestas alternativas generadas (puedes comparar si usas más de una)
                )
            )
            candidate = response.candidates[0]
            if candidate and candidate.content and candidate.content.parts:
                part = candidate.content.parts[0]
                if hasattr(part, "text"):
                    return part.text
                else:
                    return " No se encontró texto en la respuesta del modelo."
            else:
                return " La respuesta no contiene candidatos válidos."

    except Exception as e:
            return f"❌ Error during content generation: {str(e)}"
