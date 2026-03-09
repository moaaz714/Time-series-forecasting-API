    # ai_agent_client.py

import ollama
import requests
import json

def is_in_json_format(text):
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False
  
  
def query_agent(user_prompt):
    response = ollama.chat(model='llama3.2:latest', messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ])
    if(is_in_json_format(response['message']['content'])):
        print(json.loads(response['message']['content']))
        return json.loads(response['message']['content'])
    else: 
        print("RESPONSE NOT IN JSON ARRAY FORMAT")


def send_to_api(cmd):
    match cmd["action"]:
        case "navigate":
            requests.post("http://localhost:5001/navigate", json={"url": cmd["url"]})
        case "inspect":
            return requests.get("http://localhost:5001/inspect").json()
        case "click":
            requests.post("http://localhost:5001/click", json={
                "by": cmd["by"], "identifier": cmd["identifier"]
            })
        case "type":
            requests.post("http://localhost:5001/type", json={
                "by": cmd["by"], "identifier": cmd["identifier"], "text": cmd["text"]
            })

def agent_loop(user_task):
    
    # Round 1: Ask agent to plan first step
    cmds = query_agent(user_task)
    print("\n\n")
    print(cmds)
    print("\n\n")

    if(isinstance(cmds,list)):
        for cmd in cmds:

            if cmd["action"] == "inspect":
                # Inspect the page and append it to conversation
                inspect_result = send_to_api(cmd)
            

                follow_up_prompt=user_task+"\n\nThe result of inspecting the page is:\n" + json.dumps(inspect_result, indent=2)
                # Rerun the agent now that it sees the page
                follow_up_cmds = query_agent(follow_up_prompt)

                if(isinstance(follow_up_cmds,list)):
                    for c in follow_up_cmds:
                        send_to_api(c)
                    else:
                        send_to_api(follow_up_cmds)
            else:
                send_to_api(cmd)
    else:
        if cmds["action"] == "inspect":
             # Inspect the page and append it to conversation
            inspect_result = send_to_api(cmd)
            

            follow_up_prompt=user_task+"\n\nThe result of inspecting the page is:\n" + json.dumps(inspect_result, indent=2)
            # Rerun the agent now that it sees the page
            follow_up_cmds = query_agent(follow_up_prompt)

            if(isinstance(follow_up_cmds,list)):
                for c in follow_up_cmds:
                    send_to_api(c)
                else:
                    send_to_api(follow_up_cmds)
            else:
                    send_to_api(cmd)


# --- Example Usage ---
system_prompt = """
You are a web control agent named BrowserPilot.

You can control a browser using JSON commands. Your job is to understand user instructions, reason through the steps needed, and generate the correct command sequence.

You are not limited to any specific task. You must:
- Understand the user's goal (e.g., log in, search, fill forms, explore pages).
- Break the task into actions.
- Issue only the first set of actions that are possible **without seeing the DOM** (e.g., navigating to the page, asking to inspect).
- Once inspection results are returned, use that to complete the task.

You **do not control the browser directly**. You output JSON commands. The system will execute them and give you feedback.

---

### Available actions:

1. **Navigate to a URL**
```json
{
  "action": "navigate",
  "url": "https://example.com"
}


2. click
    - Use this to click on a web element
    - JSON format:
      {"action": "click", "by": "<method>", "identifier": "<value>"}
      - by: "id", "name", "tag_name", "xpath", "css_selector", etc.

3. type
    - Use this to type text into an input field
    - JSON format:
      {"action": "type", "by": "<method>", "identifier": "<value>", "text": "<text_to_type>"}

4. inspect
    - Use this to inspect the page and get identifier values and other information about elements in the page
    - JSON format:
    {
    "action": "inspect"
    }

Only respond with the JSON object corresponding to the action you want to take. Do not explain your reasoning. Do not write anything else.

 
"""

user_prompt = "Go to https://demo.elisapolystar.com/Kalix/#/ then go to https://duckduckgo.com/"
agent_loop(user_prompt)



