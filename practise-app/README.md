# Taskflow — Task Management App

A full-stack task management web application built with FastAPI and deployed on AWS EC2 with a fully automated CI/CD pipeline.

## Live Demo
http://18.234.122.79:8000

## What it does
- User registration and login with JWT authentication
- Create, read, update and delete tasks
- Filter tasks by status — All, Pending, Done
- Clean modern UI built with vanilla HTML and CSS

## Tech Stack
- **Backend:** FastAPI, Python
- **Database:** MySQL on Clever Cloud
- **Server:** AWS EC2 Ubuntu
- **Pipeline:** GitHub Actions CI/CD

## CI/CD Pipeline
Every push to the `practise-app` folder automatically:
1. Triggers GitHub Actions pipeline
2. Installs dependencies and runs automated tests
3. If tests pass — deploys latest code to AWS EC2
4. Restarts the FastAPI application automatically
5. Sends email notification on success or failure

If tests fail the deployment stops and the live app stays safe.

## Project Structure
practise-app/
├── main.py          # FastAPI app entry point
├── requirements.txt # Python dependencies
├── test_main.py     # Automated tests
├── .env             # Environment variables
└── app/
├── models.py    # Database models
├── routes.py    # API routes
└── database.py  # Database connection

## Environment Variables
DB_USER=your_database_user
DB_PASSWORD=your_database_password
DB_NAME=your_database_name
DB_HOST=your_database_host
DB_PORT=3306

## How to run locally
1. Clone the repo
2. Create `.env` file with your database credentials
3. Install dependencies
4. Run the app

## AWS Infrastructure
- **EC2:** t3.micro Ubuntu 24.04 in us-east-1
- **Security Group:** Ports 22, 80, 443, 8000 open
- **IAM Role:** EC2-CodeDeploy-Role attached
- **CloudWatch:** Auto stop alarm after 30 minutes idle
