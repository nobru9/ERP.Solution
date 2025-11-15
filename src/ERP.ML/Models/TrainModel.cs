using Microsoft.ML;
using ERP.Core.Models;
using Microsoft.ML.Data;
using System.Linq;
using System.IO;
using System;


namespace ERP.ML
{
    public class TrainModel
    {
        public static void InitializeTrain()
        {
            var mlContext = new MLContext();

            var data = mlContext.Data.LoadFromTextFile<OrderData>(
                path: "SampleData.csv",
                hasHeader: true,
                separatorChar: ','
            );

            var pipeline = mlContext.Transforms.Concatenate("Features", "Price", "Stock", "MarketingScore")
                .Append(mlContext.Regression.Trainers.Sdca(labelColumnName: "Label"));

            var model = pipeline.Fit(data);

            mlContext.Model.Save(model, data.Schema, "SalesPredictionModel.zip");
            Console.WriteLine("Modelo treinado e salvo como model.zip");
        }
    }


}
