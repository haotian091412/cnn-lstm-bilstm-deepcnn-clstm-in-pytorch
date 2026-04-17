#!/bin/bash

echo "===================================="
echo "Misclassification Analysis System"
echo "===================================="
echo ""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Check if data exists, if not generate it
if [ ! -f "$SCRIPT_DIR/data/analysis_data.json" ]; then
    echo "Generating mock data..."
    python3 "$SCRIPT_DIR/generate_mock_data.py"
    echo ""
fi

echo "Installing Python dependencies..."
pip3 install -q -r "$SCRIPT_DIR/requirements.txt"
echo ""

echo "Installing frontend dependencies..."
cd "$SCRIPT_DIR/frontend"
npm install
echo ""

echo "===================================="
echo "Starting servers..."
echo "===================================="
echo ""

# Start Flask backend in background
echo "Starting Flask backend server on port 5000..."
cd "$SCRIPT_DIR"
python3 server.py &
FLASK_PID=$!

# Wait a moment for Flask to start
sleep 2

# Start frontend dev server
echo "Starting React frontend on port 3000..."
cd "$SCRIPT_DIR/frontend"
npm run dev &
FRONTEND_PID=$!

echo ""
echo "===================================="
echo "System is running!"
echo "===================================="
echo ""
echo "Backend API:  http://localhost:5000"
echo "Frontend UI:  http://localhost:3000"
echo ""
echo "Press Ctrl+C to stop all servers"
echo ""

# Wait for user to press Ctrl+C
trap "echo ''; echo 'Stopping servers...'; kill $FLASK_PID $FRONTEND_PID 2>/dev/null; echo 'Done.'; exit" INT

while true; do
    sleep 1
done
