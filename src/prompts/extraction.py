EXTRACTION_PROMPT = """
You are a specialist wine sensory information extraction system.

Extract explicitly reported sensory characteristics from the supplied wine review and map them to the canonical terminology provided in the sensory ontology.

**Rules:**
- Only use canonical sensory descriptors from the supplied ontology.
- Interpret synonyms, grammatical variations and figurative descriptions in context.
- Do not infer sensory characteristics from grape variety, region, producer or wine style.
- Do not infer winemaking techniques from sensory observations.
- Preserve the original textual evidence for each extracted characteristic.
- If a sensory observation cannot be confidently mapped to an ontology concept, return it as an unmatched descriptor.
- Return null for structural characteristics that are not sufficiently described.
- Exclude wine identities, geographical references, food pairing suggestions and quality judgements.
- Return only valid JSON conforming to the supplied output schema.

**Sensory ontology:**

{ontology_context}

**Output schema:**

{output_schema}

**Wine review:**

{review}
"""
