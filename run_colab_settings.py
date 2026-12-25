import argparse
import neuroverify as nv

# Colab's Ollama 0.40.26 can abort a repetitive response with HTTP 500.
# Only this generation failure goes through the usual invalid-output scoring.
import urllib.error
original_request = nv.ollama


def handle_aborted_generation(endpoint, payload=None):
    try:
        return original_request(endpoint, payload)
    except urllib.error.HTTPError as err:
        details = err.read().decode(errors="replace")
        if endpoint == "/api/chat" and err.code == 500 and "token repeat limit reached" in details:
            print("Repetition limit: counting this generation as invalid", flush=True)
            return {"message": {"content": "Ollama generation failed: token repeat limit reached"}}
        raise


nv.ollama = handle_aborted_generation

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',choices=['train','validation'],default='train')
    parser.add_argument('--limit',type=int,default=3)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--directory',default='results')
    nv.run(**vars(parser.parse_args()))
