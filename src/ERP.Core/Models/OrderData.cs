using Microsoft.ML.Data;


namespace ERP.Core.Models
{

    public class OrderData
    {

        [LoadColumn(0)]
        public float Price { get; set; }

        [LoadColumn(1)]
        public float Stock { get; set; }

        [LoadColumn(2)]
        public float MarketingScore { get; set; }

        [LoadColumn(3)]
        [ColumnName("Label")]
        public float QuantitySold { get; set; }
    }

    public class OrderPrediction
    {

        [ColumnName("Score")]
        public float Score { get; set; }
    }
}