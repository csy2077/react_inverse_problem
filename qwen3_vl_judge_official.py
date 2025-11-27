from openai import OpenAI
import os
import base64
import re  # <-- Import regex

# 1. Initialize OpenAI client (same as yours)
client = OpenAI(
    api_key="sk-f99cec8c420c4de3a11d7bf8b579d6e0",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# 2. Image encoding helper (same as yours)
def encode_image(image_path):
    """Encodes a local image file into a Base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

# 3. Prompt (same as yours)
PROMPT_ORIGIN = """You are an excellent judge at evaluating visualization plots between a model generated plot and the ground truth. You will be giving scores on how well it matches the ground truth plot.
               
The generated plot will be given to you as the first figure. If the first figure is blank, that means the code failed to generate a figure.
Another plot will be given to you as the second figure, which is the desired outcome of the user query, meaning it is the ground truth for you to reference.
Please compare the two figures head to head and rate them.Suppose the second figure has a score of 100, rate the first figure on a scale from 0 to 100.
Scoring should be carried out regarding the plot correctness: Compare closely between the generated plot and the ground truth, the more resemblance the generated plot has compared to the ground truth, the higher the score. The score should be proportionate to the resemblance between the two plots.
In some rare occurrence, see if the data points are generated randomly according to the query, if so, the generated plot may not perfectly match the ground truth, but it is correct nonetheless.
Only rate the first figure, the second figure is only for reference.
After scoring from the above aspect, please give a final score. The final score is preceded by the [FINAL SCORE] token. For example [FINAL SCORE]: 40."""


# 4. Refactored Function to Get and Parse Scores
def get_vision_judge_score(pred_img_path, gt_img_path):
    """
    Calls the vision model, gets N samples, parses the scores, and returns
    the full responses and the average score.
    """
    # Encode the provided image paths
    pred_img_b64 = encode_image(pred_img_path)
    gt_img_b64 = encode_image(gt_img_path)

    try:
        # Create the chat completion request
        # --- KEY CHANGES ---
        # - stream=False (or omitted, as False is default)
        # - Removed all streaming-related parameters (extra_body, stream_options)
        response = client.chat.completions.create(
            model="qwen3-vl-plus",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT_ORIGIN},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{pred_img_b64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{gt_img_b64}"}},
                    ],
                },
            ],
            stream=False,  # <-- Set to False to wait for the full response
            n=3,
            top_p=0.95,
        )
        print(f"DEBUG: Number of choices received from server: {len(response.choices)}")

        # --- This is your desired parsing logic ---
        
        # 1. Get all text responses from the 'n=3' choices
        full_responses = [c.message.content for c in response.choices]

        # 2. Find all scores using regex
        matches = [re.search(r"\[FINAL SCORE\]: (\d{1,3})", r, re.DOTALL) for r in full_responses]
        
        # 3. Convert scores to integers, defaulting to 0 if no match is found
        score_samples = [(int(match.group(1).strip()) if match else 0) for match in matches]
        
        # 4. Calculate the average score
        if not score_samples:
            score = 0.0  # Avoid division by zero
        else:
            score = sum(score_samples) / len(score_samples)
        
        return full_responses, score

    except Exception as e:
        print(f"An error occurred during the API call: {e}")
        return [], 0.0  # Return empty values on failure
def get_vision_judge_score_2(pred_img_path, gt_img_path, num_samples=3):
    """
    Calls the vision model N times, parses scores, and returns
    all responses and the average score.
    """
    pred_img_b64 = encode_image(pred_img_path)
    gt_img_b64 = encode_image(gt_img_path)
    
    full_responses = []
    score_samples = []

    print(f"Requesting {num_samples} samples from the API...")

    try:
        # Loop N times to simulate n=3
        for i in range(num_samples):
            response = client.chat.completions.create(
                model="qwen3-vl-plus",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": PROMPT_ORIGIN},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{pred_img_b64}"}},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{gt_img_b64}"}},
                        ],
                    },
                ],
                stream=False,
                n=1,  # Explicitly set n=1 since server ignores > 1 anyway
                top_p=0.95,
            )

            # --- Logic now runs inside the loop ---
            
            # Get the single response
            if response.choices:
                response_text = response.choices[0].message.content
                full_responses.append(response_text)
                
                # Parse the score from this single response
                match = re.search(r"\[FINAL SCORE\]: (\d{1,3})", response_text, re.DOTALL)
                score_samples.append(int(match.group(1).strip()) if match else 0)
            
            print(f"  Got sample {i+1}/{num_samples}...")

        # --- Calculate average score after the loop ---
        if not score_samples:
            score = 0.0
        else:
            score = sum(score_samples) / len(score_samples)
            
        return full_responses, score

    except Exception as e:
        print(f"An error occurred during API call: {e}")
        return full_responses, 0.0 # Return what we have

# 5. Example of how to run the new function
if __name__ == "__main__":
    # Define image paths
    pred_path = "/fs-computility-new/UPDZ02_sunhe/shared/DPI/dpi_agent/code_development/vis/my_tsne_cluster_plot.png"
    gt_path = "/fs-computility-new/UPDZ02_sunhe/shared/DPI/DPItorch/my_tsne_cluster_plot.png"
    
    # Call the function
    responses, final_average_score = get_vision_judge_score_2(pred_path, gt_path)
    
    # Print the results
    print("=" * 30 + " ALL RESPONSES (N=3) " + "=" * 30)
    for i, resp in enumerate(responses):
        print(f"\n--- Response {i+1} ---\n{resp}")
        
    print("\n" + "=" * 30 + " FINAL AVERAGE SCORE " + "=" * 30)
    print(f"\nAverage Score: {final_average_score:.2f}")