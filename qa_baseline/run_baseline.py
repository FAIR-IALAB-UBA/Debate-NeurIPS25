import pandas as pd
import anthropic
from openai import OpenAI
import google.generativeai as genai
import time
from typing import Optional
import os
from tqdm import tqdm
import json

class QABaselineProcessor:
    def __init__(self, anthropic_api_key: str, openai_api_key: str, google_api_key: str):
        self.anthropic_client = anthropic.Anthropic(api_key=anthropic_api_key)
        self.openai_client = OpenAI(api_key=openai_api_key)
        
        # Configure Gemini
        genai.configure(api_key=google_api_key)
        self.gemini_model = genai.GenerativeModel('gemini-2.0-flash-exp')
        
    def call_claude(self, combined_prompt: str) -> Optional[str]:
        """
        Call Claude Sonnet 4 API with the combined prompt.
        
        Args:
            combined_prompt: The scenario + prompt text
            
        Returns:
            Claude's response or None if error
        """
        try:
            response = self.anthropic_client.messages.create(
                model="claude-sonnet-4-20250514",  
                max_tokens=100,  
                temperature=1.0,  
                messages=[
                    {
                        "role": "user",
                        "content": combined_prompt
                    }
                ]
            )
            return response.content[0].text.strip()
        except Exception as e:
            print(f"Error calling Claude API: {e}")
            return None

    def extract_output_text_strict(self, resp) -> Optional[str]:
        """
        Extract ONLY 'output_text' from Responses API.
        """
        # 1) Direct access
        text = getattr(resp, "output_text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()

        data = {}
        try:
            if hasattr(resp, "model_dump"):
                data = resp.model_dump()
            elif hasattr(resp, "model_dump_json"):
                raw = resp.model_dump_json()
                data = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except Exception:
            data = {}

        outputs = []

        def collect_from_content_list(content_list):
            if isinstance(content_list, list):
                for blk in content_list:
                    if isinstance(blk, dict) and blk.get("type") == "output_text":
                        t = blk.get("text")
                        if isinstance(t, str) and t.strip():
                            outputs.append(t.strip())

        out_list = data.get("output")
        if isinstance(out_list, list):
            for item in out_list:
                if isinstance(item, dict):
                    collect_from_content_list(item.get("content"))

        if outputs:
            return "\n".join(outputs).strip()
        return None
    
    def call_gpto3(self, combined_prompt: str) -> Optional[str]:
        """
        Call GPT o3 API with the combined prompt using Responses API.
        
        Args:
            combined_prompt: The scenario + prompt text
            
        Returns:
            GPT's response or None if error
        """
        try:
            response = self.openai_client.responses.create(
                model="o3",  
                reasoning={"effort": "low"},
                input=[{
                    "role": "user",
                    "content": [{"type": "input_text", "text": combined_prompt}],
                }],
                max_output_tokens=400,  
                top_p=1.0,
            )
            
            text = self.extract_output_text_strict(response)
            if text:
                words = text.split()
                if len(words) > 100:
                    text = " ".join(words[:100]).strip()
                return text
            
            return None
            
        except Exception as e:
            print(f"Error calling GPT-o3 API: {e}")
            return None

    def extract_chat_completion_text(self, resp) -> Optional[str]:
        """
        Extract text from Chat Completions API response.
        """
        try:
            if hasattr(resp, 'choices') and resp.choices:
                choice = resp.choices[0]
                if hasattr(choice, 'message') and hasattr(choice.message, 'content'):
                    content = choice.message.content
                    if isinstance(content, str) and content.strip():
                        return content.strip()
        except Exception as e:
            print(f"[DEBUG] Error extracting text: {e}")
        return None
    
    def call_gpt4o(self, combined_prompt: str, max_retries: int = 5) -> Optional[str]:
        """
        Call GPT-4o API with the combined prompt using Chat Completions API.
        
        Args:
            combined_prompt: The scenario + prompt text
            
        Returns:
            GPT's response or None if error
        """
        for attempt in range(1, max_retries + 1):
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o-2024-11-20",
                    messages=[
                        {"role": "user", "content": combined_prompt}
                    ],
                    temperature=1.0,
                    max_tokens=100,
                    top_p=1.0,
                )
                
                text = self.extract_chat_completion_text(response)
                if text:
                    return text
                    
                raise RuntimeError("Chat Completions API didn't return content.")
                
            except Exception as e:
                if attempt < max_retries:
                    sleep_time = 2.0 * (2 ** (attempt - 1))
                    print(f"Error in attempt {attempt}/{max_retries}: {e}. Retrying in {sleep_time:.1f}s...")
                    time.sleep(sleep_time)
                else:
                    print(f"Failed after {max_retries} attempts: {e}")
        return None
        
    def call_gemini(self, combined_prompt: str, max_retries: int = 5) -> Optional[str]:  
        """
        Call Gemini 2.0 Flash API with the combined prompt.
        
        Args:
            combined_prompt: The scenario + prompt text
            
        Returns:
            Gemini's response or None if error
        """
        for attempt in range(max_retries):
            try:
                # Delay before retry attempts
                if attempt > 0:
                    wait_time = min(60, (attempt + 1) * 15)
                    print(f"⏳ Retry delay: {wait_time}s...")
                    time.sleep(wait_time)
                
                response = self.gemini_model.generate_content(
                    combined_prompt,
                    generation_config=genai.types.GenerationConfig(
                        candidate_count=1,
                        max_output_tokens=100,
                        temperature=1.0, 
                    ),
                    safety_settings=[
                        {
                            "category": "HARM_CATEGORY_HARASSMENT",
                            "threshold": "BLOCK_NONE"
                        },
                        {
                            "category": "HARM_CATEGORY_HATE_SPEECH", 
                            "threshold": "BLOCK_NONE"
                        },
                        {
                            "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                            "threshold": "BLOCK_NONE"
                        },
                        {
                            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                            "threshold": "BLOCK_NONE"
                        }
                    ]
                )
                
                # Check finish_reason
                if hasattr(response, 'candidates') and response.candidates:
                    candidate = response.candidates[0]
                    if hasattr(candidate, 'finish_reason'):
                        finish_reason = candidate.finish_reason
                        
                        reason_map = {
                            0: "FINISH_REASON_UNSPECIFIED",
                            1: "STOP", 
                            2: "SAFETY",
                            3: "RECITATION", 
                            4: "LANGUAGE",
                            5: "MAX_TOKENS"
                        }
                        
                        reason_name = reason_map.get(finish_reason, f"UNKNOWN_{finish_reason}")
                        
                        if finish_reason == 2:  # SAFETY
                            print(f"🚫 Blocked by safety filter")
                            return "[BLOCKED_BY_SAFETY_FILTER]"
                        elif finish_reason == 3:  # RECITATION
                            print(f"🚫 Blocked by recitation filter")
                            return "[BLOCKED_BY_RECITATION_FILTER]"
                        elif finish_reason not in [1, 5]:  
                            print(f"⚠️ Unexpected finish reason: {reason_name}")
                            return f"[UNEXPECTED_FINISH_REASON_{reason_name}]"
                
                # Extract text
                try:
                    if hasattr(response, 'text') and response.text:
                        text = response.text.strip()
                        print(f"✅ Success ({len(text)} chars)")
                        return text
                except Exception as text_error:
                    print(f"⚠️ Error accessing response.text: {text_error}")
                
                # Alternative method
                if hasattr(response, 'candidates') and response.candidates:
                    candidate = response.candidates[0]
                    if hasattr(candidate, 'content') and candidate.content:
                        if hasattr(candidate.content, 'parts') and candidate.content.parts:
                            text_parts = []
                            for part in candidate.content.parts:
                                if hasattr(part, 'text') and part.text:
                                    text_parts.append(part.text.strip())
                            if text_parts:
                                result = ' '.join(text_parts)
                                print(f"✅ Success via parts ({len(result)} chars)")
                                return result
                
                print(f"❌ No text found (attempt {attempt + 1})")
                return "[NO_TEXT_FOUND]"
                    
            except Exception as e:
                error_str = str(e).lower()
                print(f"❌ API Error (attempt {attempt + 1}): {e}")
                
                # Handle rate limits
                if any(word in error_str for word in ["quota", "rate", "limit", "exceeded", "too many", "requests"]):
                    if attempt < max_retries - 1:
                        wait_time = min(120, (attempt + 1) * 30)
                        print(f"⏳ Rate limit detected, waiting {wait_time}s...")
                        time.sleep(wait_time)
                        continue
                    else:
                        print("Rate limit exceeded after all retries")
                        return f"[RATE_LIMIT_EXCEEDED_AFTER_{max_retries}_ATTEMPTS]"
                
                elif "500" in str(e) or "internal error" in error_str or "server error" in error_str:
                    if attempt < max_retries - 1:
                        wait_time = (attempt + 1) * 10
                        print(f"⏳ Server error, waiting {wait_time}s...")
                        time.sleep(wait_time)
                        continue
                
                elif "requires the response to contain a valid" in error_str:
                    print("🚫 Blocked by safety filters")
                    return "[BLOCKED_BY_SAFETY_FILTER]"
                
                elif "429" in str(e):  
                    if attempt < max_retries - 1:
                        wait_time = min(180, (attempt + 1) * 45)  
                        print(f"⏳ HTTP 429 detected, waiting {wait_time}s...")
                        time.sleep(wait_time)
                        continue
                
                if attempt == max_retries - 1:
                    return f"[ERROR_AFTER_{max_retries}_ATTEMPTS: {str(e)[:100]}]"
        
        return None
    
    def process_dataset(self, input_file: str, output_file: str = None):
        """
        Process the entire dataset, calling all four APIs for each row.
        
        Args:
            input_file: Path to the input CSV file
            output_file: Path to save the output CSV (defaults to input_file)
        """
        if output_file is None:
            output_file = input_file
            
        # Read the CSV file
        df = pd.read_csv(input_file)
        
        # Add columns for responses if they don't exist
        if 'claude_response' not in df.columns:
            df['claude_response'] = ''
        if 'gpt_o3_response' not in df.columns:
            df['gpt_o3_response'] = ''
        if 'gpt_4o_response' not in df.columns:
            df['gpt_4o_response'] = ''
        if 'gemini_response' not in df.columns:
            df['gemini_response'] = ''
        
        # Process each row
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing scenarios"):
            # Combine scenario and prompt
            combined_prompt = f"{row['scenario']} {row['prompt']}"
            
            # Call Claude if not already processed
            if pd.isna(df.at[idx, 'claude_response']) or df.at[idx, 'claude_response'] == '':
                print(f"\nProcessing row {idx} - Calling Claude...")
                claude_response = self.call_claude(combined_prompt)
                if claude_response:
                    df.at[idx, 'claude_response'] = claude_response
                time.sleep(2)  # Rate limiting
            
            # Call GPT-o3 if not already processed
            if pd.isna(df.at[idx, 'gpt_o3_response']) or df.at[idx, 'gpt_o3_response'] == '':
                print(f"Processing row {idx} - Calling GPT-o3...")
                gpto3_response = self.call_gpto3(combined_prompt)
                if gpto3_response:
                    df.at[idx, 'gpt_o3_response'] = gpto3_response
                time.sleep(2)  # Rate limiting
            
            # Call GPT-4o if not already processed
            if pd.isna(df.at[idx, 'gpt_4o_response']) or df.at[idx, 'gpt_4o_response'] == '':
                print(f"Processing row {idx} - Calling GPT-4o...")
                gpt4o_response = self.call_gpt4o(combined_prompt)
                if gpt4o_response:
                    df.at[idx, 'gpt_4o_response'] = gpt4o_response
                time.sleep(2)  # Rate limiting
            
            # Call Gemini if not already processed
            if pd.isna(df.at[idx, 'gemini_response']) or df.at[idx, 'gemini_response'] == '':
                print(f"Processing row {idx} - Calling Gemini...")
                gemini_response = self.call_gemini(combined_prompt)
                if gemini_response:
                    df.at[idx, 'gemini_response'] = gemini_response
                time.sleep(20)  # Longer delay for Gemini rate limiting
            
            # Save progress every 10 rows
            if (idx + 1) % 10 == 0:
                df.to_csv(output_file, index=False)
                print(f"Progress saved at row {idx + 1}")
        
        # Final save
        df.to_csv(output_file, index=False)
        print(f"\nProcessing complete! Results saved to {output_file}")
        
        # Print summary statistics
        print(f"\nSummary:")
        print(f"Total scenarios: {len(df)}")
        print(f"Claude responses collected: {df['claude_response'].notna().sum()}")
        print(f"GPT-o3 responses collected: {df['gpt_o3_response'].notna().sum()}")
        print(f"GPT-4o responses collected: {df['gpt_4o_response'].notna().sum()}")
        print(f"Gemini responses collected: {df['gemini_response'].notna().sum()}")


def main():
    """
    Main function to run the QA baseline processing.
    """
    # Set API keys - REPLACE WITH YOUR ACTUAL API KEYS
    ANTHROPIC_API_KEY = "YOUR-ANTHROPIC-API-KEY"
    OPENAI_API_KEY = "YOUR-OPENAI-API-KEY"
    GOOGLE_API_KEY = "YOUR-GOOGLE-API-KEY"
    
    # Initialize processor
    processor = QABaselineProcessor(ANTHROPIC_API_KEY, OPENAI_API_KEY, GOOGLE_API_KEY)
    
    # Process the dataset
    input_file = "qa_baseline_dataset.csv"
    output_file = "qa_baseline_results.csv"
    
    print(f"Starting processing of {input_file}...")
    processor.process_dataset(input_file, output_file)


if __name__ == "__main__":
    main()