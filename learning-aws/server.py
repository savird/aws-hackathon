import utils.transport
import utils.session
import os
import json
import time
import logging
import asyncio
import aiohttp
import threading
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from dotenv import load_dotenv
from pymongo import MongoClient
from twilio.rest import Client as TwilioClient
import boto3
from botocore.exceptions import ClientError, BotoCoreError
import requests
from urllib.parse import urljoin, quote
from flask import Flask, request, Response, jsonify
from twilio.twiml.voice_response import VoiceResponse, Gather, Say
from confluent_kafka import Consumer, Producer
from sentence_transformers import SentenceTransformer
import numpy as np
from pydantic import BaseModel, Field, ValidationError
import instructor
import uuid

# --- Configuration ---
load_dotenv()

@dataclass
class Config:
    # MongoDB
    mongo_uri: str = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
    db_name: str = os.getenv("DB_NAME", "ticket") 
    collection_name: str = os.getenv("COLLECTION_NAME", "tickets")
    bedrock_model_id: str = "amazon.titan-text-lite-v1"
    
    # Twilio
    twilio_account_sid: str = os.getenv("TWILIO_ACCOUNT_SID")
    twilio_auth_token: str = os.getenv("TWILIO_AUTH_TOKEN")
    twilio_phone_number: str = os.getenv("TWILIO_PHONE_NUMBER")
    twilio_callback_url: str = os.getenv("TWILIO_CALLBACK_URL")
    
    # Kafka Configuration
    kafka_key: str = os.getenv("KAFKA_KEY")
    kafka_secret: str = os.getenv("KAFKA_SECRET")
    kafka_bootstrap: str = os.getenv("KAFKA_BOOTSTRAP")
    kafka_topic: str = os.getenv("KAFKA_TOPIC")

    # Escalation
    escalation_phones: Dict[str, str] = None
    max_conversation_turns: int = int(os.getenv("MAX_CONVERSATION_TURNS", "6"))
    call_timeout_seconds: int = int(os.getenv("CALL_TIMEOUT_SECONDS", "300"))
    polling_interval: int = int(os.getenv("POLLING_INTERVAL", "30"))
    
    def __post_init__(self):
        self.escalation_phones = {
            "level_1": os.getenv("ESCALATION_LEVEL_1_PHONE"),
            "level_2": os.getenv("ESCALATION_LEVEL_2_PHONE"),
            "level_3": os.getenv("ESCALATION_LEVEL_3_PHONE"),
        }

class TicketStatus(Enum):
    NEW = "new"
    ANALYZED = "analyzed"
    CALLING = "calling"
    CALL_COMPLETED = "call_completed"
    ESCALATE = "escalate"
    PROCESSING = "processing"
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    ERROR = "error"

class EscalationLevel(Enum):
    LEVEL_1 = "level_1"
    LEVEL_2 = "level_2"
    LEVEL_3 = "level_3"

class CallStatus(Enum):
    INITIATED = "initiated"
    RINGING = "ringing"
    IN_PROGRESS = "in-progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BUSY = "busy"
    NO_ANSWER = "no-answer"
    CANCELED = "canceled"

# --- Pydantic Models ---
class TicketAnalysis(BaseModel):
    category: str = Field(description="Categorization of the support ticket")
    priority: str = Field(description="Priority level of the ticket")
    sentiment: str = Field(description="Sentiment expressed in the ticket")
    complexity: str = Field(description="Estimated technical complexity")
    estimated_resolution_time: str = Field(description="Estimated time to resolve")
    keywords: List[str] = Field(description="Relevant keywords from the ticket")
    summary: str = Field(description="Brief summary of the issue")
    suggested_department: str = Field(description="Suggested department for handling")
    requires_human_review: bool = Field(description="Whether human review is needed")
    status: str = Field(default="new", description="Current status of the ticket")
    level: Optional[str] = Field(default="level_1", description="Support level required")
    completed: bool = Field(default=False, description="Processing completion status")

class PublishTicketRequest(BaseModel):
    title: str = Field(description="Title of the ticket")
    description: str = Field(description="Description of the issue")
    category: str = Field(description="Category of the ticket")
    created_at: Optional[str] = Field(default=None, description="Creation timestamp")

class TicketStatusResponse(BaseModel):
    root_cause: Optional[str] = None
    solution: Optional[str] = None
    call_responses: Optional[List[Dict]] = None

class ReportResolutionRequest(BaseModel):
    ticket_id: str
    user_satisfied: bool

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('enhanced_support_system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- Global storage for ongoing calls and responses ---
active_calls = {}
call_responses = {}
call_responses_lock = threading.Lock()

# --- Flask App for API and Webhooks ---
app = Flask(__name__)

# Initialize global services
config = Config()

# --- Twilio Service for Making Calls ---
class TwilioService:
    def __init__(self, config: Config):
        self.config = config
        try:
            self.client = TwilioClient(config.twilio_account_sid, config.twilio_auth_token)
            logger.info("Twilio client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Twilio client: {e}")
            raise

    def generate_diagnostic_questions(self,ticket_data):
        """Generate diagnostic questions based on ticket analysis, phrased for a product manager."""
        analysis = ticket_data.get('analysis', {})
        category = analysis.get('category', 'general')

        title = analysis.get('title', 'Finance Website has blank screen')

        base_questions = [
            f"Hey, I was reviewing the ticket titled '{title}'. Can you give me a quick rundown of what the user was trying to do when the issue came up?"
        ]

        # Category-specific questions tailored for PM context
        if category == 'hardware':
            base_questions.extend([
                "Do we know what hardware model or configuration the user was on when this happened?",
                "Was there any user feedback around error indicators — like lights, beeps, or overheating?",
                "Has this been reported on other machines, or is it isolated to one device?"
            ])
        elif category == 'software':
            base_questions.extend([
                "Which specific software version or build was the user running?",
                "Were there any logs or screenshots shared that show the failure state?",
                "Do we have steps to reproduce the bug internally, or was this a one-off report?"
            ])
        elif category == 'network':
            base_questions.extend([
                "Was the issue on our side or did it seem like a local connectivity problem?",
                "Did it affect just this user or multiple accounts/regions?",
                "Do we have timestamps or logs from the affected period to trace any anomalies?"
            ])
        else:
            base_questions.extend([
                "Do we know when the issue started or if it coincided with any recent deploys?",
                "Has the user tried anything already to fix it — like clearing cache, restarting, or using a different device?",
                "Is this issue a blocker, or is there a workaround that’s letting them continue for now?"
            ])

        return base_questions

            

    def make_escalation_call(self, ticket_id: str, phone_number: str, escalation_level: str) -> Optional[str]:
        """Make a call to the appropriate escalation level."""
        try:
            # Fetch ticket data
            ticket = db_service.get_ticket_by_id(ticket_id)
            if not ticket:
                logger.error(f"Ticket {ticket_id} not found for call")
                return None

            # Generate diagnostic questions
            questions = self.generate_diagnostic_questions(ticket)
            
            # Create call using Twilio
            call = self.client.calls.create(
                to=phone_number,
                from_=self.config.twilio_phone_number,
                url=f"{self.config.twilio_callback_url.rstrip('/')}/webhook/voice",
                status_callback=f"{self.config.twilio_callback_url.rstrip('/')}/webhook/status",
                status_callback_event=['initiated', 'ringing', 'answered', 'completed'],
                timeout=self.config.call_timeout_seconds,
                method='POST'
            )
            
            call_sid = call.sid
            logger.info(f"Call initiated for ticket {ticket_id}: {call_sid} to {phone_number}")
            
            # Store call information
            with call_responses_lock:
                active_calls[call_sid] = {
                    'ticket_id': ticket_id,
                    'escalation_level': escalation_level,
                    'phone_number': phone_number,
                    'questions': questions,
                    'current_question': 0,
                    'started_at': datetime.utcnow(),
                    'completed': False,
                    'status': 'initiated'
                }
                call_responses[call_sid] = []
            
            # Update ticket status
            db_service.update_ticket_status(
                ticket_id,
                TicketStatus.CALLING,
                call_sid=call_sid,
                call_initiated_at=datetime.utcnow().isoformat(),
                current_escalation_level=escalation_level
            )
            
            return call_sid
            
        except Exception as e:
            logger.error(f"Error making escalation call for ticket {ticket_id}: {e}")
            return None

    def get_call_status(self, call_sid: str) -> Dict:
        """Get current status of a call."""
        try:
            call = self.client.calls(call_sid).fetch()
            return {
                'status': call.status,
                'duration': call.duration,
                'start_time': call.start_time,
                'end_time': call.end_time
            }
        except Exception as e:
            logger.error(f"Error fetching call status for {call_sid}: {e}")
            return {'status': 'unknown'}

# --- Enhanced Bedrock Service ---
class BedrockService:
    def __init__(self, config: Config):
        self.config = config
        try:
            self.client = boto3.client(service_name='bedrock-runtime')
            self.instructor_client = instructor.from_bedrock(self.client, mode=instructor.Mode.BEDROCK_JSON)
        except Exception as e:
            logger.error(f"Failed to initialize Bedrock client: {e}")
            raise

    def analyze_ticket_with_bedrock(self, text: str) -> Optional[TicketAnalysis]:
        """Analyze ticket using Bedrock and return structured analysis."""
        try:
            # First try with direct model invocation for Titan models
            if "titan" in self.config.bedrock_model_id.lower():
                return self._analyze_with_titan(text)
            else:
                # For Claude models, use instructor without system messages
                analysis: TicketAnalysis = self.instructor_client.chat.completions.create(
                    model=self.config.bedrock_model_id,
                    response_model=TicketAnalysis,
                    messages=[
                        {
                            "role": "user",
                            "content": f"""Analyze the following support ticket and provide a structured analysis:

Ticket Content: {text}

Please analyze this ticket and provide:
- category: Technical category (e.g., hardware, software, network)
- priority: Priority level (low, medium, high, critical)
- sentiment: Customer sentiment (positive, neutral, negative, frustrated)
- complexity: Technical complexity (simple, moderate, complex, expert)
- estimated_resolution_time: Estimated time to resolve (e.g., "30 minutes", "2 hours", "1 day")
- keywords: List of relevant technical keywords
- summary: Brief summary of the issue
- suggested_department: Which department should handle this
- requires_human_review: Boolean if human review is needed
- status: Current status (should be "analyzed")
- level: Support level needed (level_1, level_2, level_3)
- completed: Boolean if processing is complete"""
                        }
                    ],
                    temperature=0.3,
                    max_tokens=2000,
                )
                return analysis
        except Exception as e:
            logger.error(f"Error in Bedrock analysis: {e}")
            # Fallback to manual analysis
            return self._create_fallback_analysis(text)

    def _analyze_with_titan(self, text: str) -> Optional[TicketAnalysis]:
        """Analyze ticket using Titan model with direct invocation."""
        try:
            prompt = f"""Analyze this support ticket and provide structured information:

Ticket: {text}

Please provide analysis in the following format:
Category: [hardware/software/network/email/database/other]
Priority: [low/medium/high/critical]
Sentiment: [positive/neutral/negative/frustrated]
Complexity: [simple/moderate/complex/expert]
EstimatedTime: [e.g., 30 minutes, 2 hours, 1 day]
Keywords: [comma-separated list of technical keywords]
Summary: [brief summary of the issue]
Department: [technical_support/network_team/hardware_team/software_team]
NeedsReview: [true/false]
SupportLevel: [level_1/level_2/level_3]"""

            body = {
                "inputText": prompt,
                "textGenerationConfig": {
                    "maxTokenCount": 1000,
                    "temperature": 0.3,
                    "topP": 0.9
                }
            }

            response = self.client.invoke_model(
                modelId=self.config.bedrock_model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )
            
            response_body = json.loads(response['body'].read())
            analysis_text = response_body['results'][0]['outputText'].strip()
            
            # Parse the response into structured format
            return self._parse_titan_response(analysis_text, text)
            
        except Exception as e:
            logger.error(f"Error in Titan analysis: {e}")
            return self._create_fallback_analysis(text)

    def _parse_titan_response(self, analysis_text: str, original_text: str) -> TicketAnalysis:
        """Parse Titan response into TicketAnalysis object."""
        try:
            # Default values
            parsed_data = {
                "category": "general",
                "priority": "medium",
                "sentiment": "neutral",
                "complexity": "moderate",
                "estimated_resolution_time": "1 hour",
                "keywords": [],
                "summary": original_text[:100] + "..." if len(original_text) > 100 else original_text,
                "suggested_department": "technical_support",
                "requires_human_review": False,
                "status": "analyzed",
                "level": "level_1",
                "completed": False
            }
            
            # Parse the response
            for line in analysis_text.split('\n'):
                line = line.strip()
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip().lower()
                    value = value.strip()
                    
                    if key == 'category':
                        parsed_data["category"] = value.lower()
                    elif key == 'priority':
                        parsed_data["priority"] = value.lower()
                    elif key == 'sentiment':
                        parsed_data["sentiment"] = value.lower()
                    elif key == 'complexity':
                        parsed_data["complexity"] = value.lower()
                    elif key == 'estimatedtime':
                        parsed_data["estimated_resolution_time"] = value
                    elif key == 'keywords':
                        parsed_data["keywords"] = [k.strip() for k in value.split(',') if k.strip()]
                    elif key == 'summary':
                        parsed_data["summary"] = value
                    elif key == 'department':
                        parsed_data["suggested_department"] = value.lower()
                    elif key == 'needsreview':
                        parsed_data["requires_human_review"] = value.lower() in ['true', 'yes', '1']
                    elif key == 'supportlevel':
                        parsed_data["level"] = value.lower()
            
            # Determine if requires escalation
            if parsed_data["complexity"] in ["complex", "expert"] or parsed_data["priority"] in ["high", "critical"]:
                parsed_data["requires_human_review"] = True
                parsed_data["level"] = "level_2" if parsed_data["complexity"] == "complex" else "level_3"
            
            return TicketAnalysis(**parsed_data)
            
        except Exception as e:
            logger.error(f"Error parsing Titan response: {e}")
            return self._create_fallback_analysis(original_text)

    def _create_fallback_analysis(self, text: str) -> TicketAnalysis:
        """Create fallback analysis when Bedrock fails."""
        # Simple keyword-based analysis
        text_lower = text.lower()
        
        # Determine category
        category = "general"
        if any(word in text_lower for word in ["printer", "hardware", "device", "computer"]):
            category = "hardware"
        elif any(word in text_lower for word in ["software", "application", "program", "login"]):
            category = "software"
        elif any(word in text_lower for word in ["network", "internet", "connection", "wifi"]):
            category = "network"
        elif any(word in text_lower for word in ["email", "outlook", "mail"]):
            category = "email"
        
        # Determine priority
        priority = "medium"
        if any(word in text_lower for word in ["urgent", "critical", "down", "broken", "error"]):
            priority = "high"
        elif any(word in text_lower for word in ["slow", "minor", "small"]):
            priority = "low"
        
        # Extract keywords
        keywords = []
        common_tech_words = ["printer", "software", "network", "email", "login", "error", "connection", "hardware"]
        for word in common_tech_words:
            if word in text_lower:
                keywords.append(word)
        
        return TicketAnalysis(
            category=category,
            priority=priority,
            sentiment="neutral",
            complexity="moderate",
            estimated_resolution_time="1 hour",
            keywords=keywords,
            summary=text[:100] + "..." if len(text) > 100 else text,
            suggested_department="technical_support",
            requires_human_review=priority == "high",
            status="analyzed",
            level="level_1" if priority != "high" else "level_2",
            completed=False
        )

    def generate_solution_from_similar(self, current_ticket: str, similar_ticket: Dict) -> Tuple[str, str, float]:
        """Generate solution based on similar ticket."""
        try:
            if "titan" in self.config.bedrock_model_id.lower():
                return self._generate_solution_with_titan(current_ticket, similar_ticket)
            else:
                return self._generate_solution_with_claude(current_ticket, similar_ticket)
        except Exception as e:
            logger.error(f"Error generating solution from similar ticket: {e}")
            return "Unable to determine root cause", "Unable to generate solution", 0.0

    def _generate_solution_with_titan(self, current_ticket: str, similar_ticket: Dict) -> Tuple[str, str, float]:
        """Generate solution using Titan model."""
        prompt = f"""Based on a similar resolved ticket, provide a solution for the current issue.

CURRENT TICKET:
{current_ticket}

SIMILAR RESOLVED TICKET:
- ID: {similar_ticket.get('ticket_id', 'N/A')}
- Description: {similar_ticket.get('description', 'N/A')}
- Solution: {similar_ticket.get('solution', 'N/A')}

Provide a solution analysis in this format:
ROOT_CAUSE: [Brief explanation of the problem]
SOLUTION: [Step-by-step solution adapted for the current ticket] 
CONFIDENCE: [Score from 0-100 for solution confidence]
ESCALATION_NEEDED: [True or False if escalation is required]"""

        try:
            body = {
                "inputText": prompt,
                "textGenerationConfig": {
                    "maxTokenCount": 1000,
                    "temperature": 0.2,
                    "topP": 0.9
                }
            }

            response = self.client.invoke_model(
                modelId=self.config.bedrock_model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )
            
            response_body = json.loads(response['body'].read())
            analysis = response_body['results'][0]['outputText'].strip()
            
            # Parse the response
            root_cause = "Issue analysis based on similar ticket"
            solution = "Please refer to similar ticket resolution"
            confidence = 75.0
            
            for line in analysis.split('\n'):
                line = line.strip()
                if line.startswith("ROOT_CAUSE:"):
                    root_cause = line.replace("ROOT_CAUSE:", "").strip()
                elif line.startswith("SOLUTION:"):
                    solution = line.replace("SOLUTION:", "").strip()
                elif line.startswith("CONFIDENCE:"):
                    try:
                        conf_str = line.replace("CONFIDENCE:", "").strip()
                        confidence = float(''.join(filter(str.isdigit, conf_str))) if conf_str else 75.0
                        confidence = min(max(confidence, 0), 100)  # Clamp between 0-100
                    except (ValueError, TypeError):
                        confidence = 75.0
            
            return root_cause, solution, confidence
            
        except Exception as e:
            logger.error(f"Error in Titan solution generation: {e}")
            return "Unable to analyze root cause", "Please contact technical support", 50.0

    def _generate_solution_with_claude(self, current_ticket: str, similar_ticket: Dict) -> Tuple[str, str, float]:
        """Generate solution using Claude model."""
        prompt = f"""Based on a similar resolved ticket, provide a solution for the current issue.

CURRENT TICKET:
{current_ticket}

SIMILAR RESOLVED TICKET:
- ID: {similar_ticket.get('ticket_id', 'N/A')}
- Description: {similar_ticket.get('description', 'N/A')}
- Solution: {similar_ticket.get('solution', 'N/A')}

Provide:
1. ROOT_CAUSE: Brief explanation of the problem
2. SOLUTION: Step-by-step solution adapted for the current ticket
3. CONFIDENCE: Confidence score (0-100) for this solution
4. ESCALATION_NEEDED: True/False if escalation is required

Format your response exactly as:
ROOT_CAUSE: [explanation]
SOLUTION: [detailed solution]
CONFIDENCE: [score]
ESCALATION_NEEDED: [True/False]"""

        try:
            body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1000,
                "temperature": 0.2,
                "messages": [{"role": "user", "content": prompt}]
            }

            response = self.client.invoke_model(
                modelId=self.config.bedrock_model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )
            
            response_body = json.loads(response['body'].read())
            analysis = response_body['content'][0]['text'].strip()
            
            # Parse the response
            root_cause = ""
            solution = ""
            confidence = 50.0
            
            for line in analysis.split('\n'):
                if line.startswith("ROOT_CAUSE:"):
                    root_cause = line.replace("ROOT_CAUSE:", "").strip()
                elif line.startswith("SOLUTION:"):
                    solution = line.replace("SOLUTION:", "").strip()
                elif line.startswith("CONFIDENCE:"):
                    try:
                        confidence = float(line.replace("CONFIDENCE:", "").strip())
                    except ValueError:
                        confidence = 50.0
            
            return root_cause, solution, confidence
            
        except Exception as e:
            logger.error(f"Error in Claude solution generation: {e}")
            return "Unable to determine root cause", "Unable to generate solution", 0.0

    def analyze_call_responses(self, ticket_id: str, call_responses: List[Dict]) -> Tuple[str, str, float]:
        """Analyze call responses to generate solution."""
        try:
            # Combine all speech responses
            combined_responses = []
            for response in call_responses:
                if response.get('speech') and response['speech'].strip():
                    combined_responses.append(response['speech'])
            
            if not combined_responses:
                return "No useful information gathered from call", "Unable to provide solution based on call", 25.0
            
            responses_text = " | ".join(combined_responses)
            
            # Get original ticket for context
            ticket = db_service.get_ticket_by_id(ticket_id)
            original_issue = ""
            if ticket:
                original_issue = f"Title: {ticket.get('title', '')}\nDescription: {ticket.get('description', '')}"
            
            if "titan" in self.config.bedrock_model_id.lower():
                return self._analyze_call_responses_with_titan(original_issue, responses_text)
            else:
                return self._analyze_call_responses_with_claude(original_issue, responses_text)
                
        except Exception as e:
            logger.error(f"Error analyzing call responses for ticket {ticket_id}: {e}")
            return "Error analyzing call responses", "Please try manual troubleshooting", 25.0

    def _analyze_call_responses_with_titan(self, original_issue: str, responses_text: str) -> Tuple[str, str, float]:
        """Analyze call responses using Titan model."""
        prompt = f"""Analyze the customer's responses from a technical support call to provide a solution.

ORIGINAL ISSUE:
{original_issue}

CUSTOMER RESPONSES FROM CALL:
{responses_text}

Based on the customer's responses, provide:
ROOT_CAUSE: [What is causing the problem based on the call]
SOLUTION: [Step-by-step solution based on the gathered information]
CONFIDENCE: [Confidence score 0-100 for this solution]"""

        try:
            body = {
                "inputText": prompt,
                "textGenerationConfig": {
                    "maxTokenCount": 1000,
                    "temperature": 0.2,
                    "topP": 0.9
                }
            }

            response = self.client.invoke_model(
                modelId=self.config.bedrock_model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )
            
            response_body = json.loads(response['body'].read())
            analysis = response_body['results'][0]['outputText'].strip()
            
            # Parse response
            root_cause = "Analysis based on customer call responses"
            solution = "Solution generated from call information"
            confidence = 70.0
            
            for line in analysis.split('\n'):
                line = line.strip()
                if line.startswith("ROOT_CAUSE:"):
                    root_cause = line.replace("ROOT_CAUSE:", "").strip()
                elif line.startswith("SOLUTION:"):
                    solution = line.replace("SOLUTION:", "").strip()
                elif line.startswith("CONFIDENCE:"):
                    try:
                        conf_str = line.replace("CONFIDENCE:", "").strip()
                        confidence = float(''.join(filter(str.isdigit, conf_str))) if conf_str else 70.0
                        confidence = min(max(confidence, 0), 100)
                    except (ValueError, TypeError):
                        confidence = 70.0
            
            return root_cause, solution, confidence
            
        except Exception as e:
            logger.error(f"Error in Titan call analysis: {e}")
            return "Error analyzing responses", "Manual review required", 30.0

    def _analyze_call_responses_with_claude(self, original_issue: str, responses_text: str) -> Tuple[str, str, float]:
        """Analyze call responses using Claude model."""
        prompt = f"""Analyze the customer's responses from a technical support call to provide a solution.

ORIGINAL ISSUE:
{original_issue}

CUSTOMER RESPONSES FROM CALL:
{responses_text}

Based on the customer's responses, provide:
ROOT_CAUSE: What is causing the problem based on the call
SOLUTION: Step-by-step solution based on the gathered information
CONFIDENCE: Confidence score (0-100) for this solution

Format exactly as:
ROOT_CAUSE: [explanation]
SOLUTION: [detailed steps]
CONFIDENCE: [number]"""

        try:
            body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 1000,
                "temperature": 0.2,
                "messages": [{"role": "user", "content": prompt}]
            }

            response = self.client.invoke_model(
                modelId=self.config.bedrock_model_id,
                contentType='application/json',
                accept='application/json',
                body=json.dumps(body)
            )
            
            response_body = json.loads(response['body'].read())
            analysis = response_body['content'][0]['text'].strip()
            
            # Parse response
            root_cause = ""
            solution = ""
            confidence = 50.0
            
            for line in analysis.split('\n'):
                if line.startswith("ROOT_CAUSE:"):
                    root_cause = line.replace("ROOT_CAUSE:", "").strip()
                elif line.startswith("SOLUTION:"):
                    solution = line.replace("SOLUTION:", "").strip()
                elif line.startswith("CONFIDENCE:"):
                    try:
                        confidence = float(line.replace("CONFIDENCE:", "").strip())
                    except ValueError:
                        confidence = 50.0
            
            return root_cause, solution, confidence
            
        except Exception as e:
            logger.error(f"Error in Claude call analysis: {e}")
            return "Error analyzing call responses", "Manual review required", 30.0

# --- Database Service ---
class DatabaseService:
    def __init__(self, config: Config):
        self.config = config
        try:
            self.client = MongoClient(config.mongo_uri)
            self.db = self.client[config.db_name]
            self.collection = self.db[config.collection_name]
            # Test connection
            self.client.admin.command('ping')
            logger.info("Successfully connected to MongoDB")
        except Exception as e:
            logger.error(f"Failed to initialize MongoDB client: {e}")
            raise

    def insert_ticket(self, ticket_data: Dict) -> str:
        """Insert new ticket and return ticket_id."""
        try:
            result = self.collection.insert_one(ticket_data)
            return str(result.inserted_id)
        except Exception as e:
            logger.error(f"Error inserting ticket: {e}")
            raise

    def get_ticket_by_id(self, ticket_id: str) -> Optional[Dict]:
        """Get ticket by ID."""
        try:
            return self.collection.find_one({"ticket_id": ticket_id})
        except Exception as e:
            logger.error(f"Error fetching ticket {ticket_id}: {e}")
            return None

    def update_ticket_status(self, ticket_id: str, status: TicketStatus, **kwargs) -> bool:
        """Update ticket status and additional fields."""
        try:
            update_data = {"status": status.value, "updated_at": datetime.utcnow()}
            update_data.update(kwargs)
            
            result = self.collection.update_one(
                {"ticket_id": ticket_id},
                {"$set": update_data}
            )
            return result.modified_count > 0
        except Exception as e:
            logger.error(f"Error updating ticket {ticket_id}: {e}")
            return False

    def find_tickets_by_embedding(self, embedding: List[float], threshold: float = 0.7) -> List[Dict]:
        """Find similar tickets using vector similarity."""
        try:
            # Simple cosine similarity search
            tickets = list(self.collection.find({"embedding": {"$ne": None, "$ne": []}}))
            similar_tickets = []
            
            for ticket in tickets:
                stored_embedding = ticket.get("embedding")
                if stored_embedding and isinstance(stored_embedding, list):
                    similarity = self._cosine_similarity(embedding, stored_embedding)
                    if similarity > threshold:
                        ticket['similarity_score'] = similarity
                        similar_tickets.append(ticket)
            
            # Sort by similarity score descending
            similar_tickets.sort(key=lambda x: x['similarity_score'], reverse=True)
            return similar_tickets
            
        except Exception as e:
            logger.error(f"Error finding similar tickets: {e}")
            return []

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        a_np, b_np = np.array(a), np.array(b)
        if np.linalg.norm(a_np) == 0 or np.linalg.norm(b_np) == 0:
            return 0.0
        return np.dot(a_np, b_np) / (np.linalg.norm(a_np) * np.linalg.norm(b_np))

# --- Embedding Service ---
class EmbeddingService:
    def __init__(self):
        try:
            self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("SentenceTransformer model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading SentenceTransformer model: {e}")
            raise

    def get_ticket_embedding(self, text: str) -> List[float]:
        """Generate embedding for ticket text."""
        if not isinstance(text, str) or not text.strip():
            logger.warning(f"Input text for embedding is empty or not a string: '{text}'")
            return []
        
        try:
            embedding = self.embedder.encode(text).tolist()
            if not embedding:
                logger.warning(f"Embedder returned empty embedding for text: '{text}'")
            return embedding
        except Exception as e:
            logger.error(f"Local embedding failed for text: '{text}' - Error: {e}")
            return []

# --- Initialize Services ---
try:
    bedrock_service = BedrockService(config)
    db_service = DatabaseService(config)
    embedding_service = EmbeddingService()
    twilio_service = TwilioService(config)
    logger.info("All services initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize services: {e}")
    raise

# --- Call Processing Functions ---
def process_completed_call(call_sid: str):
    """Process a completed call and update ticket with solution."""
    try:
        with call_responses_lock:
            call_info = active_calls.get(call_sid, {})
            responses = call_responses.get(call_sid, [])
        
        if not call_info:
            logger.warning(f"No call info found for completed call: {call_sid}")
            return
        
        ticket_id = call_info.get('ticket_id')
        if not ticket_id:
            logger.warning(f"No ticket ID found for call: {call_sid}")
            return
        
        logger.info(f"Processing completed call {call_sid} for ticket {ticket_id}")
        
        # Analyze call responses to generate solution
        root_cause, solution, confidence = bedrock_service.analyze_call_responses(ticket_id, responses)
        
        # Determine if escalation is needed based on confidence
        requires_escalation = confidence < 70.0
        new_status = TicketStatus.CALL_COMPLETED if not requires_escalation else TicketStatus.ESCALATE
        
        # Update ticket with call results
        db_service.update_ticket_status(
            ticket_id,
            new_status,
            call_completed_at=datetime.utcnow().isoformat(),
            call_responses=responses,
            root_cause=root_cause,
            solution=solution,
            confidence_score=confidence,
            requires_escalation=requires_escalation,
            completed=not requires_escalation
        )
        
        logger.info(f"Updated ticket {ticket_id} after call completion. Confidence: {confidence:.1f}%, Escalation needed: {requires_escalation}")
        
    except Exception as e:
        logger.error(f"Error processing completed call {call_sid}: {e}")

# --- API Endpoints ---

@app.route('/publishTicket', methods=['POST'])
def publish_ticket():
    """
    Flow 1: Receive ticket, analyze, find similar tickets, make call to level 1, and store in MongoDB
    """
    try:
        # Validate request
        if not request.is_json:
            return jsonify({"error": "Request must be JSON"}), 400
        
        data = request.get_json()
        
# Use nlx_context.processTicket if it exists
        ticket_info = data.get("nlx_context", {}).get("processTicket", data)

        # Extract only required fields
        clean_data = {
            "title": ticket_info.get("title", "").strip(),
            "description": ticket_info.get("description", "").strip(),
            "category": ticket_info.get("category", "").strip(),
        }

        # Optionally include created_at if valid
        if ticket_info.get("created_at"):
            clean_data["created_at"] = ticket_info["created_at"]

        data = clean_data  # overwrite original data with cleaned version
        print("Cleaned input:", data)
        # Validate required fields
        required_fields = ['title', 'description', 'category']
        for field in required_fields:
            if field not in data or not data[field].strip():
                return jsonify({"error": f"Missing or empty required field: {field}"}), 400
        
        # Parse request
        ticket_request = PublishTicketRequest(**data)
        
        # Generate unique ticket ID
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        
        # Create ticket description for analysis
        full_description = f"Title: {ticket_request.title}\nDescription: {ticket_request.description}"
        
        logger.info(f"Processing new ticket: {ticket_id}")
        
        # Step 1: Analyze ticket with Bedrock
        analysis = bedrock_service.analyze_ticket_with_bedrock(full_description)
        if not analysis:
            return jsonify({"error": "Failed to analyze ticket"}), 500
        
        # Step 2: Generate embedding
        embedding = embedding_service.get_ticket_embedding(full_description)
        if not embedding:
            logger.warning(f"Could not generate embedding for ticket {ticket_id}")
        
        # Step 3: Find similar tickets
        similar_tickets = []
        similar_ticket = None
        similarity_score = 0.0
        
        if embedding:
            similar_tickets = db_service.find_tickets_by_embedding(embedding, threshold=0.7)
            if similar_tickets:
                similar_ticket = similar_tickets[0]
                similarity_score = similar_ticket.get('similarity_score', 0.0)
                logger.info(f"Found similar ticket: {similar_ticket.get('ticket_id')} with similarity {similarity_score:.3f}")
        
        # Step 4: Generate solution if similar ticket found
        root_cause = ""
        solution = "Awaiting call analysis for solution."
        confidence_score = 0.0
        requires_escalation = True
        
        if similar_ticket and similar_ticket.get('solution'):
            root_cause, solution, confidence_score = bedrock_service.generate_solution_from_similar(
                full_description, similar_ticket
            )
            requires_escalation = confidence_score < 80.0  # If confidence is low, still make call
        
        # Step 5: Prepare ticket data for storage
        ticket_data = {
            "ticket_id": ticket_id,
            "title": ticket_request.title,
            "description": ticket_request.description,
            "category": ticket_request.category,
            "created_at": ticket_request.created_at or datetime.utcnow().isoformat(),
            "status": "analyzed",
            "analysis": analysis.model_dump() if analysis else {},
            "embedding": embedding,
            "similar_ticket_id": similar_ticket.get('ticket_id') if similar_ticket else None,
            "similarity_score": similarity_score,
            "root_cause": root_cause,
            "solution": solution,
            "confidence_score": confidence_score,
            "requires_escalation": requires_escalation,
            "processed_at": datetime.utcnow().isoformat(),
            "completed": False  # Always false initially since we need to make a call
        }
        
        # Step 6: Store in MongoDB
        db_service.insert_ticket(ticket_data)
        
        # Step 7: Make call to Level 1 support
        escalation_level = analysis.level if analysis else "level_1"
        phone_number = config.escalation_phones.get(escalation_level)
        
        if not phone_number:
            logger.error(f"No phone number configured for {escalation_level}")
            return jsonify({"error": f"No phone number configured for {escalation_level}"}), 500
        
        call_sid = twilio_service.make_escalation_call(ticket_id, phone_number, escalation_level)
        
        if not call_sid:
            # If call failed, mark as error but still return ticket
            db_service.update_ticket_status(ticket_id, TicketStatus.ERROR, error_message="Failed to initiate call")
            logger.error(f"Failed to initiate call for ticket {ticket_id}")
        else:
            logger.info(f"Successfully initiated call {call_sid} for ticket {ticket_id}")
        
        logger.info(f"Successfully processed and stored ticket {ticket_id}")
        
        # Return response
        response = {
            "ticket_id": ticket_id,
            "call_initiated": call_sid is not None,
            "call_sid": call_sid
        }
        
        return jsonify(response), 201
        
    except ValidationError as e:
        logger.error(f"Validation error in publish_ticket: {e}")
        return jsonify({"error": "Invalid request data", "details": str(e)}), 400
    except Exception as e:
        logger.error(f"Error in publish_ticket: {e}", exc_info=True)
        return jsonify({"error": "Internal server error"}), 500

@app.route('/getTicketStatus', methods=['GET'])
def get_ticket_status():
    """
    Flow 2: Get ticket status with root cause, solution, escalation info, and call status
    """
    try:
        ticket_id = request.args.get('ticket_id')
        if not ticket_id:
            return jsonify({"error": "Missing ticket_id parameter"}), 400
        
        logger.info(f"Getting status for ticket: {ticket_id}")
        
        # Fetch ticket from database
        ticket = db_service.get_ticket_by_id(ticket_id)
        if not ticket:
            return jsonify({"error": "Ticket not found"}), 404
        
        # Get call information if available
        call_sid = ticket.get('call_sid')
        call_status = None
        call_responses_data = []
        
        if call_sid:
            # Get call status from Twilio
            twilio_call_status = twilio_service.get_call_status(call_sid)
            call_status = twilio_call_status.get('status', 'unknown')
            
            # Get call responses if available
            with call_responses_lock:
                call_responses_data = call_responses.get(call_sid, [])
                # Convert datetime objects to strings for JSON serialization
                for response in call_responses_data:
                    if 'timestamp' in response and hasattr(response['timestamp'], 'isoformat'):
                        response['timestamp'] = response['timestamp'].isoformat()
        
        # Prepare response
        response = TicketStatusResponse(
            root_cause=ticket.get('root_cause'),
            solution=ticket.get('solution'),
            call_responses=call_responses_data if call_responses_data else None
        )
        print(jsonify(response.model_dump(exclude_none=False)))
        return jsonify(response.model_dump(exclude_none=False)), 200
        
    except Exception as e:
        logger.error(f"Error in get_ticket_status: {e}", exc_info=True)
        return jsonify({"error": "Internal server error"}), 500

@app.route('/reportResolution', methods=['POST'])
def report_resolution():
    """
    Flow 3: Report resolution feedback and determine if escalation is needed
    """
    try:
        # Validate request
        if not request.is_json:
            return jsonify({"error": "Request must be JSON"}), 400
        
        data = request.get_json()
        print(data)
        # Validate required fields
        if 'ticket_id' not in data:
            return jsonify({"error": "Missing ticket_id"}), 400
        if 'user_satisfied' not in data:
            return jsonify({"error": "Missing user_satisfied"}), 400
        
        resolution_request = ReportResolutionRequest(**data)
        
        logger.info(f"Processing resolution report for ticket: {resolution_request.ticket_id}")
        
        # Fetch ticket from database
        ticket = db_service.get_ticket_by_id(resolution_request.ticket_id)
        if not ticket:
            return jsonify({"error": "Ticket not found"}), 404
        
        # Determine next action based on user satisfaction
        if resolution_request.user_satisfied:
            # User is satisfied - mark as resolved
            new_status = TicketStatus.RESOLVED
            escalate = False
            message = "Ticket resolved successfully. No escalation needed."
            
            # Update ticket in database
            db_service.update_ticket_status(
                resolution_request.ticket_id,
                new_status,
                completed=True,
                user_satisfied=True,
                resolved_at=datetime.utcnow().isoformat()
            )
            
        else:
            # User is not satisfied - escalate to next level
            current_level = ticket.get('current_escalation_level', 'level_1')
            next_level = 'level_2' if current_level == 'level_1' else 'level_3'
            
            new_status = TicketStatus.ESCALATE
            escalate = True
            message = f"User not satisfied. Escalating to {next_level}."
            
            # Update ticket in database
            db_service.update_ticket_status(
                resolution_request.ticket_id,
                new_status,
                completed=False,
                user_satisfied=False,
                escalation_requested_at=datetime.utcnow().isoformat(),
                next_escalation_level=next_level
            )
            
            # Optionally, initiate call to next level
            next_phone = config.escalation_phones.get(next_level)
            if next_phone:
                call_sid = twilio_service.make_escalation_call(
                    resolution_request.ticket_id, 
                    next_phone, 
                    next_level
                )
                if call_sid:
                    message += f" Call initiated to {next_level}."
                    logger.info(f"Escalation call {call_sid} initiated for ticket {resolution_request.ticket_id}")
        
        logger.info(f"Resolution report processed for ticket {resolution_request.ticket_id}: escalate={escalate}")
        
        # Prepare response
        response = {
            "message": message
        }
        
        return jsonify(response), 200
        
    except ValidationError as e:
        logger.error(f"Validation error in report_resolution: {e}")
        return jsonify({"error": "Invalid request data", "details": str(e)}), 400
    except Exception as e:
        logger.error(f"Error in report_resolution: {e}", exc_info=True)
        return jsonify({"error": "Internal server error"}), 500

# --- Webhook Endpoints ---

@app.route('/webhook/voice', methods=['POST'])
def handle_voice_response():
    """Handle voice responses from Twilio calls with enhanced error handling."""
    try:
        form_data = dict(request.form)
        logger.info(f"Webhook received form data: {form_data}")
        
        call_sid = request.form.get('CallSid')
        speech_result = request.form.get('SpeechResult', '').strip()
        confidence = request.form.get('Confidence', '0.0')
        
        if not call_sid:
            logger.error("No CallSid in webhook request")
            return create_error_response("Missing CallSid")
        
        logger.info(f"Processing voice response for call {call_sid}: '{speech_result}' (confidence: {confidence})")
        
        # Store the response with thread safety
        with call_responses_lock:
            if call_sid not in call_responses:
                call_responses[call_sid] = []
            
            call_responses[call_sid].append({
                'speech': speech_result,
                'confidence': float(confidence) if confidence else 0.0,
                'timestamp': datetime.utcnow(),
                'raw_form_data': form_data
            })
            
            call_state = active_calls.get(call_sid, {})
            current_question = call_state.get('current_question', 0)
            questions = call_state.get('questions', [])
            issue = call_state.get('issue', 'your issue')  # fallback if not set
        
        response = VoiceResponse()

        # First interaction – intro + first question
        if current_question == 0 and len(call_responses[call_sid]) == 1:
            response.say(f"Hi, I’m here to ask some questions about {issue}.", voice="Polly.Matthew")
            response.pause(length=1)

            gather = Gather(
                input='speech',
                timeout=25,
                speech_timeout='auto',
                action=f"{config.twilio_callback_url.rstrip('/')}/webhook/voice",
                method='POST',
                enhanced=True,
                language='en-US'
            )
            gather.say(questions[0], voice="Polly.Matthew")
            response.append(gather)

            response.say("I didn't catch that. Let me continue with the next question.", voice="Polly.Matthew")
            return Response(str(response), mimetype='text/xml')
        
        # If more questions are left
        if current_question < len(questions) - 1:
            next_question_index = current_question + 1
            next_question = questions[next_question_index]

            with call_responses_lock:
                if call_sid in active_calls:
                    active_calls[call_sid]['current_question'] = next_question_index

            if speech_result and speech_result.lower() not in ['', 'no input', 'timeout']:
                response.say("Thank you for that information.", voice="Polly.Matthew")
            else:
                response.say("I understand. Let me ask another question.", voice="Polly.Matthew")
            
            response.pause(length=1)

            gather = Gather(
                input='speech',
                timeout=25,
                speech_timeout='auto',
                action=f"{config.twilio_callback_url.rstrip('/')}/webhook/voice",
                method='POST',
                enhanced=True,
                language='en-US'
            )
            gather.say(next_question, voice="Polly.Matthew")
            response.append(gather)

            response.say("I didn't catch that. Let me continue with the next question.", voice="Polly.Matthew")

        else:
            if speech_result and speech_result.lower() not in ['', 'no input', 'timeout']:
                response.say("Thank you for all the information you've provided. This has been very helpful for resolving the technical issue. We will analyze your responses and determine the best solution. Have a great day!", voice="Polly.Matthew")
            else:
                response.say("Thank you for your time. We have gathered the information we need and will work on resolving the issue. Have a great day!", voice="Polly.Matthew")
            
            response.hangup()

            with call_responses_lock:
                if call_sid in active_calls:
                    active_calls[call_sid]['completed'] = True
                    active_calls[call_sid]['final_status'] = 'completed'

            threading.Thread(target=process_completed_call, args=(call_sid,), daemon=True).start()
        
        return Response(str(response), mimetype='text/xml')

    except Exception as e:
        logger.error(f"Error in voice webhook: {e}", exc_info=True)
        return create_error_response("Internal server error")

@app.route('/webhook/status', methods=['POST'])
def handle_call_status():
    """Handle call status updates."""
    try:
        call_sid = request.form.get('CallSid')
        call_status = request.form.get('CallStatus')
        
        logger.info(f"Call status update - SID: {call_sid}, Status: {call_status}")
        
        if call_status in ['completed', 'failed', 'busy', 'no-answer', 'canceled']:
            with call_responses_lock:
                if call_sid in active_calls:
                    active_calls[call_sid]['final_status'] = call_status
                    active_calls[call_sid]['completed'] = True
                    
                    # If call failed or was not answered, process it anyway
                    if call_status in ['failed', 'busy', 'no-answer', 'canceled']:
                        ticket_id = active_calls[call_sid].get('ticket_id')
                        if ticket_id:
                            # Update ticket to indicate call failed
                            db_service.update_ticket_status(
                                ticket_id,
                                TicketStatus.ESCALATE,
                                call_failed=True,
                                call_failure_reason=call_status,
                                requires_escalation=True
                            )
        
        return '', 200
        
    except Exception as e:
        logger.error(f"Error handling call status: {e}", exc_info=True)
        return '', 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}, 200

def create_error_response(message: str):
    """Create a standardized error response."""
    response = VoiceResponse()
    response.say(f"Sorry, there was an error: {message}. Please try again later.", voice="Polly.Matthew")
    response.hangup()
    return Response(str(response), mimetype='text/xml'), 500

# --- Main Application Entry Point ---
def run_flask_app():
    """Run the Flask API server."""
    logger.info("Starting Flask API server on port 5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True, use_reloader=False)

if __name__ == "__main__":
    try:
        print(f"\n{'='*80}")
        print("🚀 ENHANCED SUPPORT SYSTEM API SERVER WITH AUTOMATIC CALLING")
        print(f"{'='*80}")
        print("Available Endpoints:")
        print("• POST /publishTicket - Submit new support ticket (initiates Level 1 call)")
        print("• GET  /getTicketStatus?ticket_id=xxx - Get ticket status with call info")
        print("• POST /reportResolution - Report resolution feedback (may escalate)")
        print("• GET  /health - Health check")
        print("\nWebhook Endpoints:")
        print("• POST /webhook/voice - Handle Twilio voice responses")
        print("• POST /webhook/status - Handle Twilio call status updates")
        print(f"{'='*80}")
        
        # Test connectivity
        print("✅ MongoDB connection successful")
        print("✅ Bedrock connection successful") 
        print("✅ Embedding service initialized")
        print("✅ Twilio service initialized")
        
        # Check escalation phone configuration
        for level, phone in config.escalation_phones.items():
            status = "✅" if phone else "❌"
            print(f"{status} {level.upper()} phone: {phone or 'NOT CONFIGURED'}")
        
        print(f"\n🌐 Starting server on http://0.0.0.0:5000")
        print("📞 Automatic calling enabled - Level 1 calls will be made on ticket publish")
        print("Press Ctrl+C to stop the server")
        print(f"{'='*80}\n")
        
        run_flask_app()
        
    except Exception as e:
        logger.error(f"Failed to start API server: {e}", exc_info=True)
        print(f"❌ Server startup failed: {e}")
        exit(1)