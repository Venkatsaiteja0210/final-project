
const form = document.getElementById("predictionForm");

const predictBtn = document.getElementById("predictBtn");

const resultSection = document.getElementById("resultSection");

const errorMessage = document.getElementById("errorMessage");


form.addEventListener("submit", async function(event) {

    event.preventDefault();

    errorMessage.style.display = "none";
    resultSection.hidden = true;

    // Collect student information

    const studentData = {

        G1: Number(document.getElementById("g1").value),

        G2: Number(document.getElementById("g2").value),

        studytime: Number(document.getElementById("studytime").value),

        absences: Number(document.getElementById("absences").value),

        failures: Number(document.getElementById("failures").value),

        age: Number(document.getElementById("age").value),

        target_score: Number(document.getElementById("target").value)

    };

    predictBtn.disabled = true;
    predictBtn.textContent = "Predicting...";

    try {

        // Connect to Flask backend

        const response = await fetch(
            "http://127.0.0.1:5000/api/predict",
            {
                method: "POST",

                headers: {
                    "Content-Type": "application/json"
                },

                body: JSON.stringify(studentData)
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        // Display predicted score

        document.getElementById("predictedScore").textContent =
            Number(data.predicted_score).toFixed(2);

        // Display result message

        document.getElementById("resultMessage").textContent =
            data.message;

        // Display study recommendations

        const studyPlan = document.getElementById("studyPlan");

        studyPlan.replaceChildren();

        data.study_plan.forEach(function(recommendation) {

            const item = document.createElement("li");

            item.textContent = recommendation;

            studyPlan.appendChild(item);

        });

        resultSection.hidden = false;

        resultSection.scrollIntoView({
            behavior: "smooth"
        });

    }

    catch(error) {

        errorMessage.textContent =
            error.message.includes("Failed to fetch")
            ? "Cannot connect to the backend. Please start the Flask server."
            : error.message;

        errorMessage.style.display = "block";

    }

    finally {

        predictBtn.disabled = false;

        predictBtn.textContent = "Predict My Score 🚀";

    }

});
