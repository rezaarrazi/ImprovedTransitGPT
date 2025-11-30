"""Sandbox code execution tool as a plain function for LangGraph"""
from app.core.code_executor import CodeExecutor


def create_execute_python_code(code_executor: CodeExecutor):
    """Create a function to execute Python code with code_executor bound"""
    def execute_python_code(code: str) -> str:
        """
        Execute Python code in a sandboxed environment. 
        Use this tool to run code that analyzes GTFS data, creates visualizations, or performs calculations.
        The code should assign results to a variable called 'result'.
        Args:
            code: Python code string to execute
        Returns: Execution result as string
        """
        try:
            # Execute code
            result = code_executor.execute(code)
            
            if result.get("eval_success"):
                # Return the code output as string
                output = result.get("code_output")
                if output is None:
                    return "Code executed successfully but no result was returned."
                return str(output)
            else:
                # Show error with detailed information
                error_msg = result.get("error_message")
                if not error_msg or error_msg == "None" or error_msg == "":
                    # Try to get error from other fields
                    error_msg = (
                        result.get("error") or 
                        result.get("exception") or 
                        "Unknown error occurred during code execution. The code may have failed silently."
                    )
                
                # Include code snippet in error for debugging
                code_preview = code[:200] + "..." if len(code) > 200 else code
                full_error = f"{error_msg}\n\nCode snippet:\n{code_preview}"
                raise Exception(full_error)
        except Exception as e:
            # If code_executor.execute itself raises an exception, preserve it
            error_msg = str(e)
            if not error_msg or error_msg == "None":
                error_msg = f"Code execution failed: {type(e).__name__}"
            raise Exception(error_msg)
    
    return execute_python_code


def _format_result(result) -> str:
    """Format execution result for display"""
    if result is None:
        return "No result returned"
    
    if isinstance(result, dict):
        # Format dictionary result
        formatted = "Result:\n"
        for key, value in result.items():
            if key in ["map", "plot", "dataframe"]:
                formatted += f"- {key}: {type(value).__name__}\n"
            else:
                formatted += f"- {key}: {str(value)[:100]}...\n" if len(str(value)) > 100 else f"- {key}: {value}\n"
        return formatted
    
    result_str = str(result)
    if len(result_str) > 500:
        return result_str[:500] + "... (truncated)"
    return result_str
