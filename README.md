# Gmailify

AI-powered Gmail inbox management assistant that helps you achieve inbox zero using Claude AI from AWS Bedrock.

## Overview

Gmailify is an intelligent command-line tool that automatically scans, classifies, and manages your Gmail inbox. It uses AWS Bedrock's Claude models to understand email content and provides smart recommendations for actions like archiving, labeling, or unsubscribing - all with your approval.

### Key Features

- **Intelligent Classification**: Automatically categorizes emails into 10 categories (Finance, Work, Newsletters, Shopping, Notifications, Social, Travel, Promotions, Personal, Urgent)
- **Batch Processing**: Scan and process hundreds of emails efficiently with parallel AI classification
- **Smart Recommendations**: Get AI-powered suggestions for managing emails (archive, delete, label, unsubscribe)
- **Interactive Review**: Approve or reject recommendations through a user-friendly terminal interface
- **Conversational Agent**: Chat naturally to search, analyze, and manage emails
- **Safety First**: All deletes go to trash, protected labels, confirmation required for destructive actions
- **Rule Engine**: Define custom rules and protect VIP contacts from automation
- **State Management**: Track processed emails, scan history, and actions taken

## Prerequisites

- Python 3.11 or higher
- Gmail account with API access enabled
- AWS account with Bedrock access (Claude models)
- OAuth 2.0 credentials from Google Cloud Console

## Installation

1. Clone the repository:
\`\`\`bash
git clone https://github.com/tarunsinghaldotme/Gmailify.git
cd Gmailify
\`\`\`

2. Install the package:
\`\`\`bash
pip install -e .
\`\`\`

Or using Poetry:
\`\`\`bash
poetry install
\`\`\`

## Setup

### 1. Google Cloud Console Setup

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select an existing one
3. Enable the Gmail API
4. Create OAuth 2.0 credentials (Desktop app)
5. Download the credentials as \`credentials.json\`

### 2. AWS Bedrock Setup

1. Configure AWS credentials with Bedrock access:
\`\`\`bash
aws configure
\`\`\`

2. Ensure you have access to Claude models in AWS Bedrock (Sonnet and Haiku)

### 3. Initialize Gmailify

Run the setup wizard:
\`\`\`bash
gmail-agent init
\`\`\`

This will:
- Guide you through OAuth authentication with Gmail
- Set up configuration files
- Create the local SQLite database

## Usage

### Scan Your Inbox

Process unread emails and get recommendations:
\`\`\`bash
gmail-agent scan
\`\`\`

Options:
- \`--limit N\` - Process up to N emails (default: 100)
- \`--days N\` - Only scan emails from last N days
- \`--dry-run\` - Preview recommendations without executing
- \`--auto-approve\` - Skip interactive review (use with caution)

### Chat Mode

Interact conversationally with your inbox:
\`\`\`bash
gmail-agent chat
\`\`\`

Example queries:
- "Show me all emails from newsletters in the last week"
- "Find emails with attachments from work contacts"
- "Analyze my inbox and suggest cleanup actions"
- "Unsubscribe from promotional emails"

### View History

See past scans and actions:
\`\`\`bash
gmail-agent history
\`\`\`

Options:
- \`--limit N\` - Show last N scans
- \`--detailed\` - Include action details

### Re-authenticate

Refresh Gmail OAuth token:
\`\`\`bash
gmail-agent auth
\`\`\`

## Configuration

Configuration files are located in \`config/\`:

### config.yaml

Main application settings:
\`\`\`yaml
gmail:
  batch_size: 50
  max_results: 500

bedrock:
  model_id: "anthropic.claude-sonnet-4-20250514-v1:0"
  fallback_model: "anthropic.claude-3-haiku-20240307-v1:0"
  region: "us-east-1"

classification:
  categories:
    - Finance
    - Work
    - Newsletters
    # ... etc
\`\`\`

### rules.yaml

Custom rules and VIP contacts:
\`\`\`yaml
vip_contacts:
  - "boss@company.com"
  - "important@client.com"

protected_labels:
  - "Important"
  - "Work/Projects"

custom_rules:
  - condition: "sender contains 'newsletter'"
    action: "label"
    label: "Newsletters"
\`\`\`

## Architecture

### Components

- **CLI** (\`cli.py\`) - Command-line interface built with Typer
- **Gmail Client** (\`gmail_client.py\`) - Gmail API wrapper
- **Classifier** (\`classifier.py\`) - AWS Bedrock integration for AI classification
- **Rules Engine** (\`rules_engine.py\`) - Process custom rules and filters
- **Recommendation Engine** (\`recommendation.py\`) - Generate action suggestions
- **Action Executor** (\`action_executor.py\`) - Execute approved actions
- **Interactive UI** (\`interactive.py\`) - Terminal UI for reviewing recommendations
- **State Manager** (\`state.py\`) - SQLite database for tracking state

### Multi-Agent System

The conversational interface uses a coordinated multi-agent architecture:

- **Orchestrator Agent** - Routes queries to specialized agents
- **Search Agent** - Finds and retrieves emails
- **Analysis Agent** - Analyzes email patterns and content
- **Action Agent** - Executes email management actions

## Email Categories

Emails are automatically classified into:

1. **Finance** - Bank statements, invoices, payment confirmations
2. **Work** - Professional correspondence, meetings, project updates
3. **Newsletters** - Subscribed content, digests
4. **Shopping** - Orders, shipping, retail promotions
5. **Notifications** - System alerts, app notifications
6. **Social** - Social media, community updates
7. **Travel** - Bookings, itineraries, travel updates
8. **Promotions** - Marketing emails, sales, offers
9. **Personal** - Friends, family, personal matters
10. **Urgent** - Time-sensitive or high-priority emails

## Safety Features

- All email deletions go to trash (not permanent)
- Protected labels cannot be removed automatically
- VIP contacts excluded from bulk actions
- Dry-run mode to preview changes
- Interactive review before executing actions
- Comprehensive audit logging

## Development

### Project Structure

\`\`\`
gmail_agent/
├── cli.py              # CLI interface
├── config.py           # Configuration management
├── models.py           # Pydantic data models
├── gmail_client.py     # Gmail API wrapper
├── classifier.py       # AI classification
├── rules_engine.py     # Rule processing
├── state.py            # State management
├── recommendation.py   # Recommendation engine
├── interactive.py      # Interactive UI
├── action_executor.py  # Action execution
├── sender_analysis.py  # Sender statistics
├── unsubscribe.py      # Unsubscribe handling
└── agents/             # Multi-agent system
    ├── conversation.py
    ├── orchestrator.py
    ├── search_agent.py
    ├── analysis_agent.py
    └── action_agent.py
\`\`\`

### Running Tests

\`\`\`bash
pytest
\`\`\`

## Cost Considerations

- AWS Bedrock charges apply for Claude API usage
- Cost estimation shown before processing
- Use batch processing for efficiency
- Fallback to cheaper Haiku model for simple classifications

## Troubleshooting

### Authentication Issues

\`\`\`bash
# Re-authenticate with Gmail
gmail-agent auth

# Check AWS credentials
aws sts get-caller-identity
\`\`\`

### Permission Errors

Ensure your OAuth app has the following Gmail API scopes:
- \`gmail.modify\`
- \`gmail.labels\`
- \`gmail.send\`

### AWS Bedrock Access

Verify you have access to Claude models:
\`\`\`bash
aws bedrock list-foundation-models --region us-east-1
\`\`\`

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Submit a pull request

## License

[Add your license here]

## Acknowledgments

- Built with [AWS Bedrock](https://aws.amazon.com/bedrock/) and Claude AI
- Gmail API integration via [Google API Python Client](https://github.com/googleapis/google-api-python-client)
- CLI powered by [Typer](https://typer.tiangolo.com/)

## Support

For issues and questions:
- GitHub Issues: https://github.com/tarunsinghaldotme/Gmailify/issues
- Email: [your-email]

---

Made with Claude AI | Achieve Inbox Zero Intelligently
