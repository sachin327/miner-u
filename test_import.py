import sys
import os

try:
    from mineru.backend.pipeline.pipeline_analyze import ModelSingleton

    print("Import successful")
    # Verify we can get instance
    instance = ModelSingleton()
    print("Instance retrieved:", instance)
except Exception as e:
    print(f"Import failed: {e}")
    # Inspect path
    import mineru.backend.pipeline

    print("Pipeline dir:", dir(mineru.backend.pipeline))
