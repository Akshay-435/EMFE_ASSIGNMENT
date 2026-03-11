document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');
    const resultContainer = document.getElementById('result-container');
    const formContainer = form; // Form itself acts as the main content container to toggle
    const predictedAmountEl = document.getElementById('predicted-amount');
    const resetBtn = document.getElementById('reset-btn');
    const submitBtn = document.getElementById('predict-btn');
    const btnText = submitBtn.querySelector('.btn-text');
    const loader = submitBtn.querySelector('.loader');
    const errorMsg = document.getElementById('error-message');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Hide previous errors & show loading state
        errorMsg.classList.add('hidden');
        btnText.classList.add('hidden');
        loader.classList.remove('hidden');
        submitBtn.disabled = true;

        // Gather form data
        const formData = new FormData(form);
        const requestData = {
            total_bill: parseFloat(formData.get('total_bill')),
            size: parseInt(formData.get('size'), 10),
            sex: formData.get('sex'),
            smoker: formData.get('smoker'),
            day: formData.get('day'),
            time: formData.get('time')
        };

        try {
            // Send request to FastAPI backend
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(requestData)
            });

            if (!response.ok) {
                throw new Error(`Server err: ${response.statusText}`);
            }

            const data = await response.json();
            
            // Artificial delay to show off loading animation smoothly
            setTimeout(() => {
                // Update UI with calculated tip amount
                predictedAmountEl.textContent = data.predicted_tip.toFixed(2);
                
                // Transition UI states
                formContainer.classList.add('hidden');
                resultContainer.classList.remove('hidden');
                
                // Reset button state silently in background
                submitBtn.disabled = false;
                btnText.classList.remove('hidden');
                loader.classList.add('hidden');
            }, 600);

        } catch (error) {
            console.error("Prediction failed:", error);
            
            errorMsg.querySelector('p').textContent = "Failed to calculate tip. Make sure the server is running.";
            errorMsg.classList.remove('hidden');
            
            submitBtn.disabled = false;
            btnText.classList.remove('hidden');
            loader.classList.add('hidden');
        }
    });

    // Handle Reset / Calculate Another calculation
    resetBtn.addEventListener('click', () => {
        // Clear form values
        form.reset();
        
        // Toggle view
        resultContainer.classList.add('hidden');
        formContainer.classList.remove('hidden');
        errorMsg.classList.add('hidden');
    });
});
