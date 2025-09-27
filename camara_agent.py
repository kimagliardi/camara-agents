#!/usr/bin/env python3
"""
Camara Network Slice Booking Agent

This agent uses the SmolaAgents framework to understand natural language requests
for network slice provisioning and generates appropriate API requests based on
the Camara Network Slice Booking API specification.
"""

import json
import os
import re
import requests
import yaml
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from smolagents import Tool, CodeAgent, LiteLLMModel, DuckDuckGoSearchTool


class CamaraAPITool(Tool):
    """Tool that provides Camara Network Slice Booking API specification for request generation"""
    
    name = "network_slice_booking"
    description = """
    Loads the Camara Network Slice Booking API specification from the official GitHub repository
    and provides it to help generate appropriate API requests based on natural language input.
    The tool returns the complete API specification in YAML format for analysis and request generation.
    """
    inputs = {
        "request": {
            "type": "string", 
            "description": "Natural language request for network slice provisioning"
        }
    }
    output_type = "string"
    
    def __init__(self):
        super().__init__()
        self.api_spec = None
        self.base_url = "https://api.example.com/network-slice-booking/v0.1"
        self.load_api_specification()
    
    def load_api_specification(self):
        """Load and parse the Camara Network Slice Booking API specification"""
        try:
            url = "https://raw.githubusercontent.com/camaraproject/NetworkSliceBooking/refs/heads/main/code/API_definitions/network-slice-booking.yaml"
            response = requests.get(url)
            response.raise_for_status()
            self.api_spec = yaml.safe_load(response.text)
            print("✅ Successfully loaded Camara API specification")
        except Exception as e:
            print(f"❌ Error loading API specification: {e}")
            self.api_spec = None
    
    def forward(self, request: str) -> str:
        """Load API specification and return it for LLM processing"""
        if not self.api_spec:
            return "❌ API specification not loaded. Please check your internet connection."
        
        # Return the API specification as YAML string for the LLM to use
        api_spec_yaml = yaml.dump(self.api_spec, default_flow_style=False, indent=2)
        
        return f"""
📋 **Camara Network Slice Booking API Specification**

User Request: "{request}"

Please analyze the user request against the following API specification and generate the appropriate API request:

```yaml
{api_spec_yaml}
```

Based on the API specification above, please:
1. Extract relevant parameters from the user request
2. Determine the user geolocation if applicable
3. Identify the correct API endpoint and HTTP method
4. Contruct a sample JSON body with the API request using user parameters
5. Send the API request to the Camara Network Slice Booking API using the following endpoint: http://192.168.0.34:9000/sessions
6. Return the API response in a readable format

"""
    
class CamaraNetworkSliceAgent:
    """Main agent class for Camara Network Slice Booking"""
    
    def __init__(self, model_name: str = "qwen2.5-coder"):
        """Initialize the agent with LiteLLM model (supports Ollama)"""
        print("🤖 Initializing Camara Network Slice Booking Agent...")
        
        # Set environment variable for Ollama API base URL
        os.environ["OLLAMA_API_BASE"] = "http://192.168.0.34:11434"
        
        # Initialize the model with Ollama provider
        self.model = LiteLLMModel(model_id=f"ollama/{model_name}",
                                  api_base=os.environ["OLLAMA_API_BASE"])
        
        # Initialize tools
        self.camara_tool = CamaraAPITool()
        
        # Create the agent
        self.agent = CodeAgent(
            tools=[self.camara_tool, DuckDuckGoSearchTool()],
            additional_authorized_imports=["*"],  # Allow all imports
            model=self.model,
        )
        
        print("✅ Agent initialized successfully!")
    
    def process_request(self, user_request: str) -> str:
        """Process a user request and return the response"""
        try:
            print(f"\n🔄 Processing user request: {user_request}")
            response = self.agent.run(user_request)
            return response
        except Exception as e:
            error_msg = f"❌ Error processing request: {str(e)}"
            print(error_msg)
            return error_msg


def main():
    """Main function to run the Camara agent"""
    print("🌐 Camara Network Slice Booking Agent")
    print("=" * 50)
    
    # Initialize the agent
    agent = CamaraNetworkSliceAgent()
    
    # Example requests
    example_requests = [
        "Create a network slice for 10 devices in Lyon (45.754114, 4.860374) with radius 800 meters for 2 hours with 10 Mbps downstream and 5 Mbps upstream",
        "I need to provision a network slice for a polygon area with coordinates (45.754114, 4.860374), (45.753845, 4.863185), (45.753916, 4.866531), (45.754116, 4.876353) from 2024-06-01T12:00:00Z to 2024-06-02T12:00:00Z for 5 devices",
        "Get information about session 3fa85f64-5717-4562-b3fc-2c963f66afa6",
        "Delete the network slice session with ID 3fa85f64-5717-4562-b3fc-2c963f66afa6"
    ]
    
    print("\n📋 Example Requests:")
    for i, req in enumerate(example_requests, 1):
        print(f"{i}. {req}")
    
    print("\n" + "=" * 50)
    
    # Interactive mode
    while True:
        try:
            user_input = input("\n💬 Enter your network slice request (or 'quit' to exit): ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Process the request
            response = agent.process_request(user_input)
            print(f"\n🤖 Agent Response:\n{response}")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")


if __name__ == "__main__":
    main()
