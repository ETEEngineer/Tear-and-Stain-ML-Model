import torch

def patch_payload():
    file_path = "best.pt"
    output_path = "best_patched.pt"

    print("[INFO] Initiating internal metadata overwrite...")
    
    try:
        # FIX: Pass weights_only=False to allow loading custom Ultralytics model classes
        payload = torch.load(file_path, weights_only=False)
    except Exception as e:
        print(f"[ERROR] Could not load payload: {e}")
        return

    # Extract the current hardcoded names from the model object
    current_names = payload['model'].names
    print(f"[INFO] Current embedded mapping: {current_names}")

    # Inject the corrected mapping
    payload['model'].names = {0: "Stain", 1: "Tear"}
    
    # Save the modified dictionary into a new file
    torch.save(payload, output_path)
    
    print(f"[SUCCESS] Payload patched successfully.")
    print(f"[INFO] New embedded mapping: {payload['model'].names}")
    print(f"[ACTION] Delete the old 'best.pt' and rename '{output_path}' to 'best.pt'.")

if __name__ == "__main__":
    patch_payload()