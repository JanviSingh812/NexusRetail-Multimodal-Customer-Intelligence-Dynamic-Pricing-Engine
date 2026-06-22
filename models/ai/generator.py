import os
from langchain.prompts import PromptTemplate

class IncentiveResponder:
    def __init__(self):
        self.api_key_configured = os.getenv("OPENAI_API_KEY") is not None
        self.llm = None
        self.prompt_template = None
        
        self._init_langchain()
        
    def _init_langchain(self):
        # Define response generation template
        template = """
You are a Customer Experience Manager at NexusRetail.
Generate a professional, personalized response email to a customer who submitted a review.
Here is the customer analysis:
Customer Sentiment: {sentiment_summary}
Identified Issues/Feedback: {feedback_details}
Recommended Incentive: {recommended_incentive}

Guidelines:
1. Address the customer professionally and express gratitude for their feedback.
2. Specifically acknowledge the problems they faced (e.g. shipping delays, product quality issues, support failures).
3. Offer the recommended incentive clearly as a token of goodwill.
4. Keep the tone warm, empathetic, and solution-oriented.
5. Do not output anything other than the email text.

Response:
"""
        self.prompt_template = PromptTemplate(
            input_variables=["sentiment_summary", "feedback_details", "recommended_incentive"],
            template=template
        )
        
        if self.api_key_configured:
            try:
                from langchain_community.chat_models import ChatOpenAI
                self.llm = ChatOpenAI(temperature=0.7)
                print("LangChain ChatOpenAI initialized successfully.")
            except Exception as e:
                print(f"Failed to initialize ChatOpenAI: {e}. Falling back to template responder.")
                self.llm = None
        else:
            print("No OpenAI API key found. Using template-based prompt generation fallback.")
            self.llm = None

    def generate_response(self, aspect_analysis, customer_name="Valued Customer"):
        # Step 1: Analyze aspects to build details
        negatives = []
        positives = []
        incentives = []
        
        # Check aspect labels
        # aspect_analysis is like: {"shipping_speed": {"label": "negative", "score": 0.95}, ...}
        for aspect, data in aspect_analysis.items():
            label = data["label"]
            asp_clean = aspect.replace("_", " ")
            
            if label == "negative":
                negatives.append(asp_clean)
                if aspect == "shipping_speed":
                    incentives.append("free express shipping on your next order")
                elif aspect == "product_quality":
                    incentives.append("a full product replacement or 20% discount code")
                elif aspect == "customer_service":
                    incentives.append("a personal follow-up call from our manager and $15 store credit")
                elif aspect == "price_value":
                    incentives.append("a price-match refund or a 15% promotional code")
            elif label == "positive":
                positives.append(asp_clean)
                
        # Determine overall sentiment and main issues
        if negatives:
            sentiment_summary = "Dissatisfied / Needs attention"
            feedback_details = f"The customer had issues with: {', '.join(negatives)}."
            if positives:
                feedback_details += f" However, they noted positive feedback for: {', '.join(positives)}."
            
            # Combine incentives
            if incentives:
                recommended_incentive = f"We would like to offer you: {', and '.join(incentives)}."
            else:
                recommended_incentive = "A 10% coupon code (CODE: NEXUS10) for your next purchase."
        else:
            sentiment_summary = "Satisfied / Positive"
            feedback_details = "The customer expressed positive feedback, specifically mentioning: " + (", ".join(positives) if positives else "overall experience")
            recommended_incentive = "A thank-you email and early access to our VIP sale (CODE: NEXUSVIP)."
            
        # Step 2: Generate response using LLM or Fallback Template
        if self.llm:
            try:
                # Format prompt
                prompt = self.prompt_template.format(
                    sentiment_summary=sentiment_summary,
                    feedback_details=feedback_details,
                    recommended_incentive=recommended_incentive
                )
                response = self.llm.predict(prompt)
                return response.strip()
            except Exception as e:
                print(f"Error generating LLM response: {e}. Falling back to template generation.")
                
        # Heuristic fallback generator (very realistic and clean)
        return self._generate_template_email(customer_name, negatives, positives, recommended_incentive)

    def _generate_template_email(self, customer_name, negatives, positives, recommended_incentive):
        greeting = f"Dear {customer_name},\n\n"
        
        if negatives:
            body = (
                f"Thank you for sharing your valuable feedback with us. We sincerely apologize that your recent "
                f"experience did not meet your expectations. Specifically, we noted that you encountered issues regarding "
                f"{' and '.join(negatives)}.\n\n"
                f"At NexusRetail, we strive to deliver top-notch services, and we are committed to making this right. "
                f"To compensate for the inconvenience, {recommended_incentive.lower()}.\n\n"
                f"If you have any further concerns, please do not hesitate to contact our dedicated support team directly."
            )
        else:
            body = (
                f"Thank you so much for your wonderful review! We are absolutely thrilled to hear that you had a "
                f"positive experience with us, especially regarding our {' and '.join(positives) if positives else 'services'}.\n\n"
                f"We love having you as part of our community. As a token of our appreciation, we are pleased to offer you "
                f"early access to our VIP shopping event. Use code NEXUSVIP at checkout to unlock exclusive store rewards.\n\n"
                f"We look forward to serving you again soon!"
            )
            
        signoff = "\n\nWarm regards,\n\nCustomer Experience Team\nNexusRetail"
        return greeting + body + signoff
